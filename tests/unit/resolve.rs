use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use pathlink::{path_label, Link, PathLabel};
use safecast::TryCastFrom;
use tc_error::{TCError, TCResult};
use tc_ir::{
    Cond, ForEach, Id, Map, OpDef, OpRef, Public, Scalar, Subject, TCRef, Transaction, TxnId,
};
use tc_value::Value;

use super::{resolve_ref, resolve_scalar, Target};
use crate::state::tests::{TempRoot, TestTxn};
use crate::{Gateway, OpExecutor, State};

type SubjectLog = Vec<Option<Arc<State<MockTxn>>>>;

#[derive(Clone)]
struct MockTxn {
    storage: TestTxn,
    read_only: bool,
    outbound: Arc<Mutex<Vec<Link>>>,
    subjects: Arc<Mutex<SubjectLog>>,
    callback_value: Scalar,
}

impl MockTxn {
    fn new() -> (Arc<TempRoot>, Self) {
        let (root, storage) = TestTxn::new();
        let txn = Self {
            storage,
            read_only: false,
            outbound: Arc::default(),
            subjects: Arc::default(),
            callback_value: Scalar::default(),
        };

        (root, txn)
    }
}

impl Transaction for MockTxn {
    fn id(&self) -> TxnId {
        self.storage.id()
    }
}

impl tc_collection::StorageContext for MockTxn {
    type File = tc_collection::PersistentFile;

    fn context(
        &self,
    ) -> impl std::future::Future<Output = TCResult<freqfs::DirLock<tc_collection::PersistentFile>>> + Send
    {
        self.storage.context()
    }

    fn subcontext(&self, name: impl Into<String>) -> Self {
        let mut txn = self.clone();
        txn.storage = txn.storage.subcontext(name);
        txn
    }

    fn subcontext_unique(&self) -> Self {
        let mut txn = self.clone();
        txn.storage = txn.storage.subcontext_unique();
        txn
    }
}

impl Gateway for MockTxn {
    fn check_write(&self) -> TCResult<()> {
        if self.read_only {
            Err(TCError::unauthorized("read-only execution"))
        } else {
            Ok(())
        }
    }

    async fn resolve_class(&self, _identity: &Link) -> TCResult<(Arc<crate::ClassDef>, Self)> {
        Err(TCError::not_found("test Class"))
    }

    async fn get(&self, target: Link, _key: Scalar) -> TCResult<State<Self>> {
        self.outbound.lock().expect("outbound calls").push(target);
        Ok(State::from(Value::from(true)))
    }

    async fn put(&self, target: Link, _key: Scalar, _value: State<Self>) -> TCResult<()> {
        self.outbound.lock().expect("outbound calls").push(target);
        Ok(())
    }

    async fn post(&self, target: Link, _params: Map<State<Self>>) -> TCResult<State<Self>> {
        self.outbound.lock().expect("outbound calls").push(target);
        Ok(State::from(Value::from(true)))
    }

    async fn delete(&self, target: Link, _key: Scalar) -> TCResult<()> {
        self.outbound.lock().expect("outbound calls").push(target);
        Ok(())
    }
}

impl OpExecutor for MockTxn {
    async fn execute_op(
        &self,
        _definition: OpDef,
        _args: State<Self>,
        subject: Option<std::sync::Arc<State<Self>>>,
    ) -> TCResult<State<Self>> {
        self.subjects.lock().expect("subjects").push(subject);
        Ok(State::from(self.callback_value.clone()))
    }
}

#[tokio::test]
async fn fold_item_cannot_replace_an_accumulator_binding() {
    let (_root, mut txn) = MockTxn::new();
    let item: Id = "item".parse().unwrap();
    let collision = Scalar::Map(Map::from_iter([(item.clone(), Scalar::default())]));
    txn.callback_value = collision.clone();
    let op = OpDef::Post(vec![("result".parse().unwrap(), Scalar::default())]);
    let subject = State::Tuple(vec![State::from(1_u64), State::from(2_u64)]);
    for (value, expected_calls) in [(collision, 0), (Scalar::Map(Map::new()), 1)] {
        let params = Map::from_iter([
            (
                "item_name".parse().unwrap(),
                State::from(Value::from("item")),
            ),
            ("op".parse().unwrap(), State::Scalar(Scalar::Op(op.clone()))),
            ("value".parse().unwrap(), State::from(value)),
        ]);

        let error = subject
            .post(&txn, &["fold".parse().unwrap()], params)
            .await
            .err()
            .unwrap();

        assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);
        assert_eq!(txn.subjects.lock().unwrap().len(), expected_calls);
    }
}

#[tokio::test]
async fn preserves_outbound_transaction_and_concrete_subject() {
    const MATH: PathLabel = path_label(&["lib", "example-devco", "math", "1.0.0"]);
    const FLAG: PathLabel = path_label(&["lib", "example-devco", "flag", "1.0.0"]);

    let (_root, txn) = MockTxn::new();
    let target = Link::from(MATH);
    let get = TCRef::Op(OpRef::Get((
        Subject::Link(target.clone()),
        Scalar::default(),
    )));

    fn assert_send_static(_: &(impl Send + 'static)) {}

    let held = Arc::strong_count(&txn.outbound);
    let unpolled = {
        let caller = txn.clone();
        resolve_ref(get.clone(), &caller, None)
    };

    assert_send_static(&unpolled);
    assert_eq!(Arc::strong_count(&txn.outbound), held + 1);
    assert!(txn.outbound.lock().unwrap().is_empty());
    drop(unpolled);
    assert_eq!(Arc::strong_count(&txn.outbound), held);

    resolve_ref(get, &txn, None).await.expect("outbound GET");
    assert_eq!(&*txn.outbound.lock().expect("outbound calls"), &[target]);

    let subject = State::from(Value::from("instance"));
    let cond = TCRef::Cond(Box::new(Cond::new(
        TCRef::Op(OpRef::Get((Subject::Link(FLAG.into()), Scalar::default()))),
        Scalar::Op(OpDef::Post(vec![(
            "result".parse().unwrap(),
            Scalar::default(),
        )])),
        Scalar::default(),
    )));

    let subject = Arc::new(subject);
    resolve_scalar(cond.into(), &HashMap::new(), &txn, Some(&subject))
        .await
        .expect("nested OpDef");

    let for_each = TCRef::ForEach(Box::new(ForEach::new(
        Scalar::Tuple(vec![Scalar::from(1_u64), Scalar::from(2_u64)]),
        OpDef::Post(vec![("result".parse().unwrap(), Scalar::default())]).into(),
        "item".parse().unwrap(),
    )));

    resolve_scalar(for_each.into(), &HashMap::new(), &txn, Some(&subject))
        .await
        .expect("iteration");

    let subjects = txn.subjects.lock().expect("subjects");
    assert_eq!(subjects.len(), 3);
    assert!(subjects
        .iter()
        .all(|recorded| Arc::ptr_eq(recorded.as_ref().unwrap(), &subject)));
}

#[tokio::test]
async fn conditions_reject_returned_references_and_qualified_state_links_use_the_gateway() {
    use tc_value::class::NativeClass;

    let (_root, txn) = MockTxn::new();
    let reference: tc_ir::IdRef = "$input".parse().unwrap();
    let values = HashMap::from([(
        reference.id().clone(),
        State::from(Scalar::from(TCRef::Id(reference.clone()))),
    )]);

    let cond = Scalar::from(TCRef::Cond(Box::new(Cond::new(
        TCRef::Id(reference),
        Scalar::default(),
        Scalar::default(),
    ))));

    let error = resolve_scalar(cond, &values, &txn, None)
        .await
        .err()
        .unwrap();

    assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);

    let number = tc_value::ValueType::Number(tc_value::NumberType::Number);
    let target = Link::new(
        "https://example.com".parse().unwrap(),
        number.path().append(pathlink::label("add")),
    );

    let get = TCRef::Op(OpRef::Get((
        Subject::Link(target.clone()),
        Scalar::default(),
    )));

    resolve_ref(get, &txn, None).await.unwrap();
    assert_eq!(*txn.outbound.lock().unwrap(), [target]);
}

#[tokio::test]
async fn read_only_resolution_rejects_effects_but_allows_calculation_and_literals() {
    use tc_collection::StorageContext;
    use tc_value::class::NativeClass;

    const FLAG: pathlink::PathLabel =
        pathlink::path_label(&["lib", "example-devco", "flag", "1.0.0"]);

    const TREE: pathlink::PathLabel =
        pathlink::path_label(&["service", "example-devco", "tree", "1.0.0"]);

    let (_root, mut txn) = MockTxn::new();
    let dtype = tc_value::ValueType::Number(tc_value::NumberType::Number);
    let schema = tc_collection::btree::BTreeSchema::try_from(vec![
        tc_collection::btree::BTreeColumnSchema {
            name: "item".into(),
            dtype,
        },
    ])
    .unwrap();

    let tree = crate::Collection::<MockTxn>::create(
        txn.subcontext_unique().context().await.unwrap(),
        tc_collection::collection::CollectionSchema::BTree(schema),
    )
    .await
    .unwrap();

    let crate::Collection::BTree(tree) = tree else {
        unreachable!()
    };

    tree.insert_row(&txn, vec![1u64.into()]).await.unwrap();
    let subject = Arc::new(State::from(crate::Collection::BTree(tree.clone())));

    let error = subject
        .put(
            &txn,
            &["insert".parse().unwrap()],
            Scalar::Tuple(Vec::new()),
            State::Tuple(vec![State::from(2_u64)]),
        )
        .await
        .unwrap_err();

    assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);

    let values = HashMap::from([
        ("tree".parse().unwrap(), subject.as_ref().clone()),
        ("number".parse().unwrap(), State::from(Value::from(3u64))),
    ]);

    let target = Target::new(
        Subject::Ref(
            tc_ir::IdRef::new("number".parse().unwrap()),
            pathlink::PathBuf::new(),
        ),
        &values,
        Some(subject.as_ref()),
    )
    .unwrap();

    assert!(matches!(target, Target::Borrowed(state, _) if std::ptr::eq(state, &values["number"])));
    let key = Scalar::from(TCRef::Id("$tree".parse().unwrap()));
    let value = Scalar::from(TCRef::Op(OpRef::Get((
        Subject::Link(FLAG.into()),
        Scalar::default(),
    ))));

    for target in [
        "$self/insert".parse().unwrap(),
        "$tree/insert".parse().unwrap(),
        Subject::Link(TREE.into()),
        Subject::Link(Link::new(
            "https://example.com".parse().unwrap(),
            tc_collection::TensorType.path(),
        )),
    ] {
        let put = TCRef::Op(OpRef::Put((target, key.clone(), value.clone())));
        let error = resolve_scalar(put.into(), &values, &txn, Some(&subject))
            .await
            .err()
            .unwrap();

        assert_eq!(error.code(), tc_error::ErrorKind::BadRequest);
        assert!(txn.outbound.lock().unwrap().is_empty());
    }

    txn.read_only = true;

    for receiver in [pathlink::label("self"), pathlink::label("tree")] {
        let put = OpRef::Put((
            Subject::Ref(
                tc_ir::IdRef::new(receiver.into()),
                pathlink::PathBuf::new().append(pathlink::label("insert")),
            ),
            Scalar::default(),
            Scalar::Tuple(vec![Scalar::from(2u64)]),
        ));

        let delete = OpRef::Delete((
            Subject::Ref(tc_ir::IdRef::new(receiver.into()), pathlink::PathBuf::new()),
            Scalar::Tuple(vec![Scalar::from(1u64)]),
        ));

        for operation in [put, delete] {
            let error = resolve_scalar(TCRef::Op(operation).into(), &values, &txn, Some(&subject))
                .await
                .err()
                .unwrap();

            assert_eq!(error.code(), tc_error::ErrorKind::Unauthorized);
            assert!(tree.contains_row(txn.id(), &[1u64.into()]).await.unwrap());
            assert!(!tree.contains_row(txn.id(), &[2u64.into()]).await.unwrap());
        }
    }

    let target = Link::from(pathlink::path_label(&[
        "service", "example", "readonly", "1.0.0",
    ]));

    for operation in [
        OpRef::Put((
            Subject::Link(target.clone()),
            Scalar::default(),
            Scalar::default(),
        )),
        OpRef::Delete((Subject::Link(target), Scalar::default())),
    ] {
        let error = resolve_ref(TCRef::Op(operation), &txn, None)
            .await
            .err()
            .unwrap();

        assert_eq!(error.code(), tc_error::ErrorKind::Unauthorized);
    }

    assert!(txn.outbound.lock().unwrap().is_empty());

    let add = OpRef::Post((
        Subject::Ref(
            tc_ir::IdRef::new(pathlink::label("number").into()),
            pathlink::PathBuf::new().append(pathlink::label("add")),
        ),
        [("r".parse().unwrap(), Scalar::from(2u64))]
            .into_iter()
            .collect(),
    ));

    let result = resolve_scalar(TCRef::Op(add).into(), &values, &txn, None)
        .await
        .unwrap();

    assert_eq!(Value::opt_cast_from(result), Some(5u64.into()));

    let schema = tc_collection::tensor::TensorSchema::new(
        tc_value::NumberType::UInt(number_general::UIntType::U64),
        vec![2].into(),
        None,
    )
    .unwrap();

    let literal = OpRef::Put((
        Subject::Link(
            tc_collection::TensorType
                .path()
                .to_string()
                .parse()
                .unwrap(),
        ),
        Scalar::from(Value::from(schema)),
        Scalar::Tuple(vec![Scalar::from(3u64), Scalar::from(4u64)]),
    ));

    let result = resolve_ref(TCRef::Op(literal), &txn, None).await.unwrap();
    let State::Collection(crate::Collection::Tensor(tensor)) = result else {
        panic!("literal must construct a fresh Tensor");
    };

    assert_eq!(
        tensor.read_value(txn.id(), &[1]).await.unwrap(),
        4u64.into()
    );
}
