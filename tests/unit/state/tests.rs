use std::sync::Arc;

use bytes::Bytes;
use destream::{de, en};
use futures::{stream, StreamExt, TryStreamExt};
use number_general::{FloatType, Number};
use pathlink::{path_label, PathLabel};
use safecast::{CastFrom, TryCastFrom};
use tc_collection::PersistentFile;
use tc_ir::{IntoView, Map, NetworkTime, Scalar, Transaction, TxnId};
use tc_value::{class::NativeClass, NumberType, Value};

pub(crate) use self::temp_root::TempRoot;
use crate::{ClassDef, ClassInstance, Collection, Object, State, Tensor};

#[path = "../../common/temp_root.rs"]
mod temp_root;

#[derive(Clone, Debug)]
pub(crate) struct TestTxn {
    id: TxnId,
    root: freqfs::DirLock<PersistentFile>,
    path: Vec<String>,
    next: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(crate) classes: std::collections::BTreeMap<pathlink::Link, Arc<ClassDef>>,
    // Last: release this transaction's directory handle before its cleanup owner.
    _temp: Arc<TempRoot>,
}

impl TestTxn {
    pub(crate) fn new() -> (Arc<TempRoot>, Self) {
        let temp = TempRoot::new();
        let cache = freqfs::Cache::<PersistentFile>::new(
            16 * 1024 * 1024,
            None,
            0,
            std::time::Duration::from_secs(3),
        );

        let root = cache
            .load(temp.path().to_path_buf())
            .expect("load transaction root");

        let txn = Self {
            id: TxnId::from_parts(NetworkTime::from_nanos(1), 1),
            root,
            path: Vec::new(),
            next: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            classes: Default::default(),
            _temp: Arc::clone(&temp),
        };

        (temp, txn)
    }
}

impl Transaction for TestTxn {
    fn id(&self) -> TxnId {
        self.id
    }
}

impl tc_collection::StorageContext for TestTxn {
    type File = PersistentFile;

    fn context(
        &self,
    ) -> impl std::future::Future<Output = tc_error::TCResult<freqfs::DirLock<PersistentFile>>> + Send
    {
        let root = self.root.clone();
        let mut path = vec![self.id.to_string()];
        path.extend(self.path.clone());
        async move {
            let mut current = root;
            for name in path {
                let next = {
                    let mut dir = current.write().await;
                    dir.get_or_create_dir(name)
                        .map_err(tc_error::TCError::internal)?
                };

                current = next;
            }

            Ok(current)
        }
    }

    fn subcontext(&self, name: impl Into<String>) -> Self {
        let mut txn = self.clone();
        txn.path.push(name.into());
        txn
    }

    fn subcontext_unique(&self) -> Self {
        self.subcontext(format!("literal-{}", {
            self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        }))
    }
}

pub(crate) async fn dense_tensor(txn: &TestTxn, shape: &[u64], values: &[f32]) -> Tensor<TestTxn> {
    let dtype = tc_value::number_type_path(&NumberType::Float(FloatType::F32));
    let encoded = destream_json::encode(((dtype, shape), values)).unwrap();
    destream_json::try_decode(txn.clone(), encoded)
        .await
        .unwrap()
}

type TestState = State<TestTxn>;

async fn tensor_values<T: CastFrom<number_general::Number>>(
    tensor: &Tensor<TestTxn>,
    txn: &TestTxn,
) -> Vec<T> {
    tensor
        .elements(txn.id())
        .await
        .unwrap()
        .map_ok(T::cast_from)
        .try_collect()
        .await
        .unwrap()
}

async fn encode_json<T>(value: T) -> Vec<u8>
where
    T: for<'en> en::IntoStream<'en>,
{
    destream_json::encode(value)
        .expect("encode json payload")
        .map_err(|err| err.to_string())
        .try_fold(Vec::new(), |mut acc, chunk| async move {
            acc.extend_from_slice(&chunk);
            Ok(acc)
        })
        .await
        .expect("collect json payload")
}

async fn decode_json<T>(context: T::Context, bytes: Vec<u8>) -> Result<T, String>
where
    T: de::FromStream,
{
    let stream = stream::iter(vec![Ok::<Bytes, std::io::Error>(Bytes::from(bytes))]);
    destream_json::try_decode(context, stream)
        .await
        .map_err(|err| err.to_string())
}

#[test]
fn state_casts_to_value_and_value_vector() {
    for value in [Value::from(7_u64), Value::Number(1.25_f64.into())] {
        let Value::Number(expected) = value else {
            unreachable!()
        };

        let state = TestState::from(Value::Number(expected));
        assert!(Number::can_cast_from(&&state));
        assert_eq!(Number::opt_cast_from(&state), Some(expected));
        assert_eq!(
            tc_collection::CollectionState::as_number(&state),
            Some(expected)
        );
    }

    for state in [
        TestState::from(Value::None),
        TestState::from(Value::from("7")),
        TestState::Tuple(vec![TestState::from(Value::from(7_u64))]),
        TestState::Map(Default::default()),
    ] {
        assert!(!Number::can_cast_from(&&state));
        assert!(Number::opt_cast_from(&state).is_none());
        assert!(tc_collection::CollectionState::as_number(&state).is_none());
    }

    let value = Value::try_cast_from(TestState::from(Value::from(7_u64)), |_| "invalid value")
        .expect("cast scalar state to value");

    assert_eq!(value, Value::from(7_u64));

    let values = Vec::<Value>::try_cast_from(
        TestState::Tuple(vec![
            TestState::from(Value::from(1_u64)),
            TestState::from(Value::from(2_u64)),
        ]),
        |_| "invalid row",
    )
    .expect("cast tuple state to value vector");

    assert_eq!(values, vec![Value::from(1_u64), Value::from(2_u64)]);

    assert_eq!(
        Value::opt_cast_from(TestState::Tuple(vec![])),
        Some(Value::Tuple(vec![]))
    );

    for depth in [tc_value::MAX_VALUE_DEPTH, tc_value::MAX_VALUE_DEPTH + 1] {
        let mut value = Value::from(7_u64);
        for _ in 0..depth {
            value = Value::Tuple(vec![value]);
        }

        let state = TestState::from(value);
        let accepted = depth == tc_value::MAX_VALUE_DEPTH;
        assert_eq!(Value::can_cast_from(&state), accepted);
        assert_eq!(Value::opt_cast_from(state.clone()).is_some(), accepted);
        assert_eq!(Vec::<Value>::can_cast_from(&state), accepted);
        assert_eq!(Vec::<Value>::opt_cast_from(state).is_some(), accepted);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recursive_value_conversions_share_one_depth_allowance() {
    tokio::spawn(async {
        let limit = tc_value::MAX_VALUE_DEPTH;
        for (state_depth, scalar_depth, value_depth) in [
            (0, 0, limit),
            (0, limit, 0),
            (limit, 0, 0),
            (21, 21, 22),
            (21, 21, 23),
            (limit + 1, 0, 0),
            (0, limit + 1, 0),
            (0, 0, limit + 1),
        ] {
            let mut value = Value::from(7_u64);
            for _ in 0..value_depth {
                value = Value::Tuple(vec![value]);
            }

            let mut scalar = Scalar::Value(value);
            for _ in 0..scalar_depth {
                scalar = Scalar::Tuple(vec![scalar]);
            }

            let mut state = TestState::Scalar(scalar);
            for _ in 0..state_depth {
                state = State::Tuple(vec![state]);
            }

            let accepted = state_depth + scalar_depth + value_depth <= limit;
            assert_eq!(Value::can_cast_from(&state), accepted);
            let converted = Value::opt_cast_from(state);
            assert_eq!(converted.is_some(), accepted);
            if let Some(value) = converted {
                assert!(value.within_depth(limit));
                let mut leaf = &value;
                for _ in 0..state_depth + scalar_depth + value_depth {
                    let Value::Tuple(items) = leaf else {
                        panic!("expected tuple")
                    };

                    assert_eq!(items.len(), 1);
                    leaf = &items[0];
                }

                assert_eq!(leaf, &Value::from(7_u64));
            }
        }

        let embedded = Value::Tuple(vec![7_u64.into()]);
        let singleton = TestState::from(embedded.clone());
        assert_eq!(Vec::<Value>::opt_cast_from(singleton), Some(vec![embedded]));
        let structural = TestState::from(Scalar::Tuple(vec![
            Scalar::from(7_u64),
            Scalar::Tuple(vec![Scalar::from(8_u64)]),
        ]));

        assert!(Vec::<Value>::can_cast_from(&structural));
        assert_eq!(
            Vec::<Value>::opt_cast_from(structural),
            Some(vec![7_u64.into(), Value::Tuple(vec![8_u64.into()])])
        );

        for empty in [
            TestState::Tuple(vec![]),
            TestState::Scalar(Scalar::Tuple(vec![])),
            TestState::from(Scalar::Tuple(vec![])),
            TestState::from(Value::Tuple(vec![])),
        ] {
            assert!(Value::can_cast_from(&empty));
            assert_eq!(Value::opt_cast_from(empty), Some(Value::Tuple(vec![])));
        }

        for rejected in [
            TestState::Map(Map::new()),
            TestState::from(Scalar::Map(Map::new())),
            TestState::from(Scalar::from(tc_ir::TCRef::Id("$foo".parse().unwrap()))),
        ] {
            let state = TestState::Tuple(vec![TestState::from(7_u64), rejected]);
            assert!(!Value::can_cast_from(&state));
            assert!(Value::opt_cast_from(state.clone()).is_none());
            assert!(!Vec::<Value>::can_cast_from(&state));
            assert!(Vec::<Value>::opt_cast_from(state).is_none());
        }
    })
    .await
    .unwrap();
}

#[test]
fn scalar_value_tuple_uses_canonical_state_tuple_conversion() {
    let tuple = TestState::from(Value::Tuple(vec![1u64.into(), 2u64.into()]));
    assert!(Vec::<TestState>::can_cast_from(&tuple));
    let values = Vec::<TestState>::opt_cast_from(tuple).unwrap();
    assert_eq!(values.len(), 2);
    assert_eq!(Value::opt_cast_from(values[1].clone()), Some(2u64.into()));
}

#[tokio::test]
async fn class_instance_round_trip_is_self_contained() {
    const VECTOR: PathLabel = path_label(&["class", "example-devco", "vector", "1.0.0"]);

    let parent = tc_ir::SCALAR_TUPLE.into();
    let prototype: Map<_> = [(
        "dimensions".parse().expect("member ID"),
        Scalar::from(Value::from(3_u64)),
    )]
    .into_iter()
    .collect();

    let class = ClassDef::new(VECTOR.into(), parent, prototype);
    let borrowed = tbon::en::encode(&class)
        .unwrap()
        .try_fold(Vec::new(), |mut bytes, chunk| async move {
            bytes.extend_from_slice(&chunk);
            Ok(bytes)
        })
        .await
        .unwrap();

    let owned = tbon::en::encode(class.clone())
        .unwrap()
        .try_fold(Vec::new(), |mut bytes, chunk| async move {
            bytes.extend_from_slice(&chunk);
            Ok(bytes)
        })
        .await
        .unwrap();

    assert_eq!(borrowed, owned);
    let members: Map<_> = [(
        "name".parse().expect("member ID"),
        TestState::from(Value::from("v")),
    )]
    .into_iter()
    .collect();

    let instance = ClassInstance::new(
        TestState::Tuple(vec![TestState::from(1_u64)]),
        class.clone(),
        members,
    );

    let state = TestState::from(Object::Instance(instance));

    let (_view_root, view_txn) = TestTxn::new();
    let encoded = encode_json(state.into_view(view_txn).await.expect("instance view")).await;
    let (_decode_root, decode_txn) = TestTxn::new();
    let decoded: TestState = decode_json(decode_txn, encoded)
        .await
        .expect("decode instance");

    let State::Object(object) = decoded else {
        panic!("expected decoded object")
    };

    let Object::Instance(instance) = *object else {
        panic!("expected decoded instance")
    };

    assert_eq!(instance.class(), &class);
    assert!(matches!(&instance.parent(), State::Tuple(items) if items.len() == 1));
    assert_eq!(instance.members().len(), 1);

    let class_state = TestState::from(Object::Class(class.clone()));
    let (_class_view_root, class_view_txn) = TestTxn::new();
    let encoded = encode_json(
        class_state
            .into_view(class_view_txn)
            .await
            .expect("Class view"),
    )
    .await;

    let (_class_decode_root, class_decode_txn) = TestTxn::new();
    let decoded: TestState = decode_json(class_decode_txn, encoded)
        .await
        .expect("decode Class");

    assert!(matches!(
        &decoded,
        State::Object(object) if matches!(object.as_ref(), Object::Class(decoded) if decoded == &class)
    ));

    let body = String::from_utf8(encode_json(class.clone()).await).unwrap();
    for (name, fields) in [
        ("missing parent", "[]".to_owned()),
        ("missing class", "[null]".to_owned()),
        ("missing members", format!("[null,{body}]")),
        ("non-map members", format!("[null,{body},[]]")),
        (
            "duplicate member",
            format!("[null,{body},{{\"x\":null,\"x\":null}}]"),
        ),
    ] {
        let path = crate::StateType::Object(crate::ObjectType::Instance).path();
        let bytes = format!("{{\"{path}\":{fields}}}").into_bytes();
        let (_root, txn) = TestTxn::new();
        assert!(
            decode_json::<TestState>(txn, bytes).await.is_err(),
            "{name}: {fields}"
        );
    }

    let path = crate::StateType::Object(crate::ObjectType::Instance).path();
    let prefix = Bytes::from(format!("{{\"{path}\":[null,{body},{{}},"));
    let (_root, txn) = TestTxn::new();
    let input = stream::iter([Ok::<_, std::io::Error>(prefix)]).chain(stream::poll_fn(|_| {
        panic!("decoder requested the extra field")
    }));

    assert!(destream_json::try_decode::<_, _, TestState>(txn, input)
        .await
        .is_err());

    let malformed = std::collections::BTreeMap::from([(
        path.to_string(),
        ((), class, Map::<Scalar>::new(), ()),
    )]);

    let chunks = tbon::en::encode(malformed)
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let (_root, txn) = TestTxn::new();
    let input = stream::iter(chunks.into_iter().map(Ok::<_, std::io::Error>));
    assert!(tbon::de::try_decode::<_, _, TestState>(txn, input)
        .await
        .is_err());
}

#[tokio::test]
async fn tensor_round_trip() {
    let (_root, txn) = TestTxn::new();
    let tensor = dense_tensor(&txn, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).await;

    let state = TestState::Collection(Collection::Tensor(tensor));

    let (_view_root, view_txn) = TestTxn::new();
    let encoded = encode_json(state.into_view(view_txn).await.expect("state view")).await;
    // Tuple indices and map keys delegate independent storage contexts.
    let nested = format!(
        "[{{\"left\":{0}}},{{\"right\":{0}}}]",
        std::str::from_utf8(&encoded).unwrap()
    )
    .into_bytes();

    let (_nested_root, nested_txn) = TestTxn::new();
    let decoded: TestState = decode_json(nested_txn.clone(), nested).await.unwrap();
    let State::Tuple(items) = &decoded else {
        panic!("nested tuple")
    };

    let State::Map(left) = &items[0] else {
        panic!("left map")
    };

    let State::Map(right) = &items[1] else {
        panic!("right map")
    };

    let State::Collection(Collection::Tensor(left)) = &left[&"left".parse::<tc_ir::Id>().unwrap()]
    else {
        panic!("left tensor")
    };

    let State::Collection(Collection::Tensor(right)) =
        &right[&"right".parse::<tc_ir::Id>().unwrap()]
    else {
        panic!("right tensor")
    };

    left.write_value(&nested_txn, &[0, 0], number_general::Number::from(9_f32))
        .await
        .unwrap();

    assert_eq!(
        tensor_values::<f32>(left, &nested_txn).await,
        vec![9., 2., 3., 4.]
    );

    assert_eq!(
        tensor_values::<f32>(right, &nested_txn).await,
        vec![1., 2., 3., 4.]
    );

    // Cancel after the first collection is decoded and the next tuple stalls.
    let (_pending_root, pending_txn) = TestTxn::new();
    let before = Arc::strong_count(&pending_txn.next);
    let owner = Arc::new(());
    let observer = Arc::downgrade(&owner);
    let (ready, waiting) = tokio::sync::oneshot::channel();
    let mut ready = Some(ready);
    let pending = stream::poll_fn(move |_| {
        let _keep_alive = &owner;
        if let Some(ready) = ready.take() {
            ready.send(()).unwrap();
        }

        std::task::Poll::Pending::<Option<Bytes>>
    });

    let prefix = format!("[{},[", std::str::from_utf8(&encoded).unwrap());
    let source = stream::iter([Bytes::from(prefix)]).chain(pending);
    let mut decoding = Box::pin(destream_json::decode::<_, TestState>(
        pending_txn.clone(),
        source,
    ));

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            result = &mut decoding => panic!("unexpected completion: {result:?}"),
            ready = waiting => ready.unwrap(),
        }
    })
    .await
    .unwrap();

    assert!(observer.upgrade().is_some());
    drop(decoding);
    assert!(observer.upgrade().is_none());
    assert_eq!(Arc::strong_count(&pending_txn.next), before);
}

#[tokio::test]
async fn tensor_view_streams_across_storage_blocks() {
    let (_root, txn) = TestTxn::new();
    use tc_collection::collection::CollectionSchema;
    use tc_collection::StorageContext;

    let schema = tc_collection::tensor::TensorSchema::new(
        NumberType::Float(FloatType::F32),
        vec![8192].into(),
        None,
    )
    .unwrap();

    let collection = Collection::<TestTxn>::create(
        txn.subcontext_unique().context().await.unwrap(),
        CollectionSchema::Tensor(schema),
    )
    .await
    .unwrap();

    let state = TestState::Collection(collection);
    let encoded =
        destream_json::encode(state.into_view(txn).await.expect("streamed state view")).unwrap();

    assert!(
        encoded
            .try_fold(0usize, |n, chunk| async move { Ok(n + chunk.len()) })
            .await
            .unwrap()
            > 8192
    );
}

#[tokio::test]
async fn state_map_round_trip_uses_plain_json_object() {
    let mut map = Map::new();
    map.insert(
        "status".parse().expect("id"),
        TestState::from(Value::from("ok")),
    );

    map.insert(
        "count".parse().expect("id"),
        TestState::from(Value::from(7_u64)),
    );

    let state = TestState::Map(map);

    let (_view_root, view_txn) = TestTxn::new();
    let encoded = encode_json(state.into_view(view_txn).await.expect("state view")).await;
    let text = String::from_utf8(encoded.clone()).expect("utf-8");
    assert!(text.starts_with('{'));
    assert!(!text.contains(&tc_ir::SCALAR_MAP.to_string()));
    assert!(text.contains("\"status\""));
    assert!(text.contains("\"count\""));

    let (_decode_root, decode_txn) = TestTxn::new();
    let decoded: TestState = decode_json(decode_txn, encoded)
        .await
        .expect("decode state");

    assert!(matches!(&decoded, State::Map(_)));
}

#[path = "stack_tests.rs"]
mod stack_tests;
