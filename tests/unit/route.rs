use pathlink::{Link, PathLabel, path_label};
use safecast::TryCastFrom;
use tc_ir::{Map, OpDef, Public, Route, Scalar};
use tc_value::Value;

use crate::{ClassDef, ClassInstance, Gateway, Object, OpExecutor, State, state::tests::TestTxn};
use super::route_scalar;

impl Gateway for TestTxn {
    fn check_write(&self) -> tc_error::TCResult<()> {
        Ok(())
    }

    async fn resolve_class(
        &self,
        identity: &Link,
    ) -> tc_error::TCResult<(std::sync::Arc<ClassDef>, Self)> {
        self.classes
            .get(identity)
            .cloned()
            .map(|class| (class, self.clone()))
            .ok_or_else(|| tc_error::TCError::not_found("test Class"))
    }

    async fn get(&self, _target: Link, _key: Scalar) -> tc_error::TCResult<State<Self>> {
        Err(tc_error::TCError::not_found("test target"))
    }

    async fn put(
        &self,
        _target: Link,
        _key: Scalar,
        _value: State<Self>,
    ) -> tc_error::TCResult<()> {
        Err(tc_error::TCError::not_found("test target"))
    }

    async fn post(
        &self,
        _target: Link,
        _params: Map<State<Self>>,
    ) -> tc_error::TCResult<State<Self>> {
        Err(tc_error::TCError::not_found("test target"))
    }

    async fn delete(&self, _target: Link, _key: Scalar) -> tc_error::TCResult<()> {
        Err(tc_error::TCError::not_found("test target"))
    }
}

impl OpExecutor for TestTxn {
    async fn execute_op(
        &self,
        definition: OpDef,
        _args: State<Self>,
        _subject: Option<std::sync::Arc<State<Self>>>,
    ) -> tc_error::TCResult<State<Self>> {
        Ok(State::Scalar(Scalar::Op(definition)))
    }
}

#[tokio::test]
async fn scalar_attributes_construct_subjects_only_for_methods() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tc_ir::{IdRef, OpRef, Subject, TCRef};

    const MISSING: PathLabel = path_label(&["lib", "test", "missing", "1.0.0"]);

    let (_root, txn) = TestTxn::new();
    let literal = Scalar::from(TCRef::Id(IdRef::new("literal".parse().unwrap())));
    for scalar in [Scalar::default(), Scalar::from(42_u64), literal] {
        let result = route_scalar(&scalar, || panic!("unused subject"))
            .get()
            .unwrap()(&txn, Scalar::default())
        .await
        .unwrap();

        assert_eq!(Scalar::opt_cast_from(result), Some(scalar));
    }

    let reference = Scalar::from(TCRef::Op(OpRef::Get((
        Subject::Link(MISSING.into()),
        Scalar::default(),
    ))));

    let error = route_scalar(&reference, || panic!("unused subject"))
        .get()
        .unwrap()(&txn, Scalar::default())
    .await
    .unwrap_err();

    assert!(error.to_string().contains("test target"));

    let nested = State::Map(
        [("value".parse().unwrap(), State::from(reference.clone()))]
            .into_iter()
            .collect(),
    );

    let map = State::Map([("nested".parse().unwrap(), nested)].into_iter().collect());
    let result = map
        .get(
            &txn,
            &["nested".parse().unwrap(), "value".parse().unwrap()],
            Scalar::default(),
        )
        .await
        .unwrap();

    assert_eq!(Scalar::opt_cast_from(result), Some(reference));

    let key: tc_ir::Id = "key".parse().unwrap();
    for op in [
        OpDef::Get((key.clone(), vec![])),
        OpDef::Put((key.clone(), "value".parse().unwrap(), vec![])),
        OpDef::Post(vec![]),
        OpDef::Delete((key, vec![])),
    ] {
        let calls = AtomicUsize::new(0);
        let scalar = Scalar::Op(op.clone());
        let bind = || {
            calls.fetch_add(1, Ordering::Relaxed);
            State::from(42_u64)
        };

        let unsupported = route_scalar(&scalar, bind);
        if matches!(op, OpDef::Get(_)) {
            assert!(unsupported.post().is_none());
        } else {
            assert!(unsupported.get().is_none());
        }

        let handler = route_scalar(&scalar, bind);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        match op {
            OpDef::Get(_) => {
                handler.get().unwrap()(&txn, Scalar::default())
                    .await
                    .unwrap();
            }
            OpDef::Put(_) => {
                handler.put().unwrap()(&txn, Scalar::default(), State::default())
                    .await
                    .unwrap();
            }
            OpDef::Post(_) => {
                handler.post().unwrap()(&txn, Map::new()).await.unwrap();
            }
            OpDef::Delete(_) => {
                handler.delete().unwrap()(&txn, Scalar::default())
                    .await
                    .unwrap();
            }
        }

        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }
}

#[tokio::test]
async fn static_routes_native_number_operations() {
    let routes = tc_ir::ScalarRoutes::<State<TestTxn>>::default();
    let path: pathlink::PathBuf = "/scalar/value/number/add".parse().unwrap();
    let handler = routes.route(&path).expect("number route");
    let get = handler.get().expect("GET handler");
    let (_root, txn) = TestTxn::new();
    let result = get(
        &txn,
        Scalar::Tuple(vec![
            Scalar::from(Value::Number(2.into())),
            Scalar::from(Value::Number(3.into())),
        ]),
    )
    .await
    .expect("add");

    assert_eq!(Value::opt_cast_from(result), Some(Value::from(5_u64)));

    let get = routes.route(&path).unwrap().get().unwrap();
    let overflow = get(
        &txn,
        Scalar::Tuple(vec![
            Scalar::from(Value::from(u64::MAX)),
            Scalar::from(Value::from(1u64)),
        ]),
    )
    .await;

    assert_eq!(
        overflow.unwrap_err().code(),
        tc_error::ErrorKind::BadRequest
    );

    let get = routes.route(&path).unwrap().get().unwrap();
    assert!(get(
        &txn,
        Scalar::Tuple(vec![
            Scalar::from(Value::from(1u64)),
            Scalar::from(Value::from(1u64))
        ])
    )
    .await
    .is_ok());

    for (left, right) in [
        (number_general::Number::from(u64::MAX), 1u64.into()),
        (number_general::Number::from(i64::MIN), (-1i64).into()),
    ] {
        let params = [
            ("l".parse().unwrap(), State::from(Value::Number(left))),
            ("r".parse().unwrap(), State::from(Value::Number(right))),
        ]
        .into_iter()
        .collect();

        let error = routes.route(&path).unwrap().post().unwrap()(&txn, params)
            .await
            .unwrap_err();

        assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);
    }

    let path: pathlink::PathBuf = "/scalar/value/number/gt".parse().unwrap();
    let params = Map::from_iter([
        ("l".parse().unwrap(), State::from(3_u64)),
        ("r".parse().unwrap(), State::from(2_u64)),
    ]);

    let result = routes.post(&txn, &path, params).await.unwrap();
    assert_eq!(Value::opt_cast_from(result), Some(Value::from(true)));
}

#[tokio::test]
async fn native_values_own_their_operations() {
    let (_root, txn) = TestTxn::new();
    let number = State::from(Value::Number(2.into()));
    let null = State::default();
    let none_path = tc_value::class::NativeClass::path(&tc_value::ValueType::None);
    for wire in ["null".to_string(), format!(r#"{{"{none_path}":null}}"#)] {
        let input = futures::stream::iter([bytes::Bytes::from(wire)]);
        let decoded: State<TestTxn> = destream_json::decode(txn.clone(), input).await.unwrap();
        assert_eq!(Value::opt_cast_from(decoded.clone()), Some(Value::None));
        let params = Map::from_iter([("r".parse().unwrap(), decoded)]);
        let result = null
            .post(&txn, &["eq".parse().unwrap()], params)
            .await
            .unwrap();

        assert_eq!(Value::opt_cast_from(result), Some(Value::from(true)));
    }

    let empty = State::<TestTxn>::Tuple(Vec::new());
    assert!(!empty.is_none());
    assert!(null.is_none());

    let mut params = Map::new();
    params.insert("r".parse().unwrap(), State::from(Value::Number(3.into())));
    let add_path = ["add".parse().unwrap()];
    let handler = number.route(&add_path).expect("number handler");
    let sum = handler.post().expect("POST handler")(&txn, params)
        .await
        .expect("add");

    assert_eq!(Value::opt_cast_from(sum), Some(Value::from(5_u64)));

    let maximum = State::from(Value::from(u64::MAX));
    let params = [("r".parse().unwrap(), State::from(1u64))]
        .into_iter()
        .collect();

    let error = maximum.route(&add_path).unwrap().post().unwrap()(&txn, params)
        .await
        .unwrap_err();

    assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);

    let path = pathlink::PathBuf::from(pathlink::path_label(&["example"]));
    let link = State::from(Value::Link(path.to_string().parse().unwrap()));
    let eq_path = ["eq".parse().unwrap()];
    let params = [(
        "r".parse().unwrap(),
        State::from(Value::String(path.to_string())),
    )]
    .into_iter()
    .collect();

    let equal = link.route(&eq_path).unwrap().post().unwrap()(&txn, params)
        .await
        .unwrap();

    assert_eq!(Value::opt_cast_from(equal), Some(Value::from(false)));

    for (left, right, expected) in [
        (
            Value::Link(path.clone().into()),
            Value::Link(path.clone().into()),
            true,
        ),
        (
            Value::from(path.to_string()),
            Value::Link(path.clone().into()),
            false,
        ),
        (
            Value::Tuple(vec![Value::Link(path.clone().into())]),
            Value::Tuple(vec![Value::from(path.to_string())]),
            false,
        ),
        (Value::from(7_u64), Value::from(7_f64), true),
        (Value::from(7_u64), Value::from("7"), false),
    ] {
        let subject = State::from(left);
        for (method, expected) in [("eq", expected), ("ne", !expected)] {
            let params = Map::from_iter([("r".parse().unwrap(), State::from(right.clone()))]);
            let result = subject
                .post(&txn, &[method.parse().unwrap()], params)
                .await
                .unwrap();

            assert_eq!(Value::opt_cast_from(result), Some(Value::from(expected)));
        }
    }

    let template = State::from(Value::from("{{link}} {{number}} {{string}}"));
    let render_path = ["render".parse().unwrap()];
    let params = [
        ("link".parse().unwrap(), link),
        ("number".parse().unwrap(), State::from(7u64)),
        ("string".parse().unwrap(), State::from(Value::from("text"))),
    ]
    .into_iter()
    .collect();

    let rendered = template.route(&render_path).unwrap().post().unwrap()(&txn, params)
        .await
        .unwrap();

    assert_eq!(
        Value::opt_cast_from(rendered),
        Some(Value::String(format!("{path} 7 text")))
    );

    let params = [("link".parse().unwrap(), State::from(Value::None))]
        .into_iter()
        .collect();

    let error = template.route(&render_path).unwrap().post().unwrap()(&txn, params)
        .await
        .unwrap_err();

    assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);

    let template = State::from(Value::from("{{string}}{{number}}"));
    let params = Map::from_iter([
        (
            "string".parse().unwrap(),
            State::from(Value::from("x".repeat(1024 * 1024))),
        ),
        ("number".parse().unwrap(), State::from(7_u64)),
    ]);

    let error = template.post(&txn, &render_path, params).await.unwrap_err();
    assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);

    let tuple = State::Tuple(vec![
        State::from(1_u64),
        State::from(2_u64),
        State::from(3_u64),
    ]);

    let mut params = Map::new();
    params.insert("start".parse().unwrap(), State::from(1_u64));
    params.insert("stop".parse().unwrap(), State::from(3_u64));
    let slice_path = ["slice".parse().unwrap()];
    let handler = tuple.route(&slice_path).expect("tuple handler");
    let slice = handler.post().expect("POST handler")(&txn, params)
        .await
        .expect("slice");

    assert!(matches!(&slice, State::Tuple(items) if items.len() == 2));

    {
        for invalid in [
            number_general::Number::from(-1i64),
            0.5.into(),
            f64::NAN.into(),
            f64::INFINITY.into(),
            [1., 1.].into(),
        ] {
            let error = tuple
                .get(&txn, &[], Scalar::from(Value::Number(invalid)))
                .await
                .unwrap_err();

            assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);
        }

        for valid in [
            number_general::Number::from(1u64),
            1f64.into(),
            [1., 0.].into(),
        ] {
            let result = tuple
                .get(&txn, &[], Scalar::from(Value::Number(valid)))
                .await
                .unwrap();

            assert_eq!(Value::opt_cast_from(result), Some(Value::from(2u64)));
        }
    }

    for parameter in ["start", "stop"] {
        for invalid in [
            number_general::Number::from(u64::MAX),
            0.5.into(),
            f64::NAN.into(),
            f64::INFINITY.into(),
            [1., 1.].into(),
        ] {
            let mut params: Map<_> = [
                ("start".parse().unwrap(), State::from(0u64)),
                ("stop".parse().unwrap(), State::from(3u64)),
            ]
            .into_iter()
            .collect();

            params.insert(
                parameter.parse().unwrap(),
                State::from(Value::Number(invalid)),
            );

            let error = tuple.route(&slice_path).unwrap().post().unwrap()(&txn, params)
                .await
                .unwrap_err();

            assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);
        }
    }

    let params = [
        (
            "start".parse().unwrap(),
            State::from(Value::Number((-2i64).into())),
        ),
        (
            "stop".parse().unwrap(),
            State::from(Value::Number(3f64.into())),
        ),
    ]
    .into_iter()
    .collect();

    let result = tuple.route(&slice_path).unwrap().post().unwrap()(&txn, params)
        .await
        .unwrap();

    assert!(matches!(result, State::Tuple(items) if items.len() == 2));

    let map = State::Map(
        [("get".parse().unwrap(), State::from(42_u64))]
            .into_iter()
            .collect(),
    );

    let root = State::Map(
        [("nested".parse().unwrap(), map.clone())]
            .into_iter()
            .collect(),
    );

    for (subject, path) in [(&map, vec![]), (&root, vec!["nested".parse().unwrap()])] {
        let answer = subject
            .get(&txn, &path, Scalar::from(Value::from("get")))
            .await
            .unwrap();

        assert_eq!(Value::opt_cast_from(answer), Some(Value::from(42_u64)));
        let whole = subject.get(&txn, &path, Scalar::default()).await.unwrap();
        assert!(matches!(whole, State::Map(items) if items.contains_key("get")));
    }
}

#[tokio::test]
async fn terminal_tensor_members_delegate_keys_and_return_read_only_views() {
    use crate::Collection;

    const CLASS: pathlink::PathLabel =
        pathlink::path_label(&["class", "example-devco", "tensor", "1.0.0"]);

    let (_root, txn) = TestTxn::new();
    let tensor = crate::state::tests::dense_tensor(&txn, &[2], &[1.0, 2.0]).await;

    let members = Map::from_iter([(
        "data".parse().unwrap(),
        State::from(Collection::Tensor(tensor)),
    )]);

    let instance = ClassInstance::new(
        State::Tuple(vec![]),
        ClassDef::new(CLASS.into(), tc_ir::SCALAR_TUPLE.into(), Map::new()),
        members.clone(),
    );

    let member_path = ["data".parse().unwrap()];
    let key = Scalar::Tuple(vec![Scalar::from(1_u64)]);
    for subject in [State::Map(members), State::from(Object::Instance(instance))] {
        let point = subject.get(&txn, &member_path, key.clone()).await.unwrap();
        assert_eq!(Value::opt_cast_from(point), Some(Value::from(2.0_f32)));

        let error = subject
            .get(&txn, &member_path, Scalar::Tuple(Vec::new()))
            .await
            .unwrap_err();

        assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);

        let view = subject
            .get(&txn, &member_path, Scalar::default())
            .await
            .unwrap();

        let State::Collection(Collection::Tensor(view)) = view else {
            panic!("expected a Tensor view");
        };

        assert!(view.write_value(&txn, &[1], 0.0_f32.into()).await.is_err());
    }
}

#[tokio::test]
async fn concatenation_enforces_the_text_output_limit() {
    let (_root, txn) = TestTxn::new();
    let path = ["concat".parse().unwrap()];
    let bytes = 1024 * 1024;
    let left = State::from(Value::from("x".repeat(bytes - 2)));
    for (suffix, accepted) in [("é", true), ("é!", false)] {
        let params = Map::from_iter([("r".parse().unwrap(), State::from(Value::from(suffix)))]);
        let result = left.post(&txn, &path, params).await;
        if accepted {
            assert!(
                matches!(result.unwrap(), State::Scalar(Scalar::Value(Value::String(text))) if text.len() == bytes)
            );
        } else {
            assert_eq!(result.unwrap_err().code(), tc_error::ErrorKind::BadRequest);
        }
    }
}

#[tokio::test]
async fn number_routes_use_checked_operations() {
    let (_root, txn) = TestTxn::new();
    let subject = State::from(5_u64);
    for (method, expected) in [
        ("sub", Value::from(3_u64)),
        ("mul", Value::from(10_u64)),
        ("div", Value::from(2.5_f64)),
        ("ne", Value::from(true)),
        ("lt", Value::from(false)),
        ("le", Value::from(false)),
        ("ge", Value::from(true)),
        ("and", Value::from(true)),
        ("or", Value::from(true)),
        ("xor", Value::from(false)),
    ] {
        let args = Map::from_iter([("r".parse().unwrap(), State::from(2_u64))]);
        let result = subject
            .post(&txn, &[method.parse().unwrap()], args)
            .await
            .unwrap();

        assert_eq!(Value::opt_cast_from(result), Some(expected));
    }

    let result = subject
        .post(&txn, &["not".parse().unwrap()], Map::new())
        .await
        .unwrap();

    assert_eq!(Value::opt_cast_from(result), Some(Value::from(false)));

    let zero = Map::from_iter([("r".parse().unwrap(), State::from(0_u64))]);
    let error = subject
        .post(&txn, &["div".parse().unwrap()], zero)
        .await
        .unwrap_err();

    assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);

    let subject = State::from(Value::Tuple(vec![Value::from(5_u64)]));
    let params = Map::from_iter([("r".parse().unwrap(), State::Tuple(vec![State::from(5_u64)]))]);
    let error = subject
        .post(&txn, &["eq".parse().unwrap()], params)
        .await
        .unwrap_err();

    assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);
}
