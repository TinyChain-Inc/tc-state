//! Native public routing for universal state and user-defined objects.

use std::borrow::Cow;
use std::collections::btree_map::Entry;
use std::future::Future;

use number_general::{IntType, NumberClass, UIntType};
use pathlink::PathSegment;
use safecast::TryCastFrom;
use tc_ir::{
    DeleteHandler, GetHandler, Handler, Map, OpDef, PostHandler, PutHandler, Route, Scalar,
};
use tc_value::Value;

use super::state::items;
use super::{ClassDef, ClassInstance, Object, State};

/// Trusted host capability for executing a bound operation definition.
///
/// State routes bind methods; the server owns scheduling, admission, deadlines,
/// and cancellation. This capability does not independently grant permissions.
pub trait OpExecutor: super::Gateway {
    fn execute_op(
        &self,
        definition: OpDef,
        args: State<Self>,
        subject: Option<std::sync::Arc<State<Self>>>,
    ) -> impl Future<Output = tc_error::TCResult<State<Self>>> + Send;
}

impl<'a, Txn> Handler<'a, State<Txn>> for &'a ClassDef
where
    Txn: OpExecutor,
{
    fn get<'txn>(self: Box<Self>) -> Option<GetHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, parent| {
            Box::pin(async move {
                let instance = ClassInstance::new(State::from(parent), (*self).clone(), Map::new());
                let state = State::from(Object::Instance(instance));
                state.check_depth()?;
                Ok(state)
            })
        }))
    }

    fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, members| {
            Box::pin(async move {
                let instance = ClassInstance::new(State::default(), (*self).clone(), members);
                let state = State::from(Object::Instance(instance));
                state.check_depth()?;
                Ok(state)
            })
        }))
    }
}

impl<Txn> Route<State<Txn>> for ClassDef
where
    Txn: OpExecutor,
{
    fn route<'a>(&'a self, path: &[PathSegment]) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>> {
        path.is_empty()
            .then(|| Box::new(self) as Box<dyn Handler<'a, State<Txn>>>)
    }
}

impl<Txn> Route<State<Txn>> for Object<Txn>
where
    Txn: OpExecutor,
{
    fn route<'a>(&'a self, path: &[PathSegment]) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>> {
        match self {
            Self::Class(class) => class.route(path),
            Self::Instance(instance) => route_instance(instance, path),
        }
    }
}

fn route_instance<'a, Txn>(
    instance: &'a ClassInstance<Txn>,
    path: &[PathSegment],
) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>>
where
    Txn: OpExecutor,
{
    let Some((_name, _suffix)) = path.split_first() else {
        return instance.parent().route(path);
    };

    Some(Box::new(InstanceHandler {
        instance,
        path: path.to_vec(),
    }))
}

struct InstanceHandler<'a, Txn: OpExecutor> {
    instance: &'a ClassInstance<Txn>,
    path: Vec<PathSegment>,
}

enum OwnedMember<Txn: tc_collection::StorageContext> {
    State(State<Txn>),
    Method(Txn, OpDef),
    Parent,
}

async fn instance_member<Txn: OpExecutor>(
    instance: &ClassInstance<Txn>,
    txn: &Txn,
    name: &tc_ir::Id,
) -> tc_error::TCResult<OwnedMember<Txn>> {
    let (mut class, mut scope) = txn.resolve_class(instance.class().identity()).await?;
    if class.digest() != instance.class().digest() {
        return Err(tc_error::TCError::bad_request(
            super::ClassError::DefinitionDigestMismatch,
        ));
    }

    let mut ancestry = super::class::Ancestry::default();
    loop {
        ancestry
            .visit(class.identity())
            .map_err(tc_error::TCError::bad_request)?;

        if let Some(value) = class.prototype().get(name) {
            return Ok(match value {
                Scalar::Op(definition) => OwnedMember::Method(scope, definition.clone()),
                value => OwnedMember::State(State::from(value.clone())),
            });
        }

        let Some(superclass) = class.user_defined_superclass() else {
            return Ok(OwnedMember::Parent);
        };

        ancestry
            .check_next(superclass)
            .map_err(tc_error::TCError::bad_request)?;

        (class, scope) = txn.resolve_class(superclass).await?;
    }
}

// Structural selection owns no execution policy. Native leaves retain their
// concrete routes, and bound methods retain their original subject and origin.
enum Selected<'a, Txn: tc_collection::StorageContext> {
    Native(Cow<'a, State<Txn>>, Vec<PathSegment>, String),
    Member(Cow<'a, State<Txn>>, String),
    Method(Box<dyn Handler<'a, State<Txn>> + 'a>, String),
}

impl<'a, Txn: OpExecutor> InstanceHandler<'a, Txn> {
    async fn select(
        self,
        txn: &Txn,
        observe_member: bool,
    ) -> tc_error::TCResult<Selected<'a, Txn>> {
        let mut state = None;
        let mut path = self.path.as_slice();
        // Public routing preserves this path while Maps transparently consume
        // segments; an Instance delegation starts a new diagnostic boundary.
        let mut diagnostic = path;
        loop {
            let step = state.map_or(StructuralStep::Instance(self.instance), |state| {
                structural_step(state, path)
            });

            match step {
                StructuralStep::Parent(parent) => state = Some(parent),
                StructuralStep::Child(member) => {
                    state = Some(member);
                    path = &path[1..];
                }
                StructuralStep::Member(member) => {
                    return Ok(Selected::Member(
                        Cow::Borrowed(member),
                        path_string(diagnostic),
                    ));
                }
                StructuralStep::Instance(instance) => {
                    let name = path[0]
                        .as_str()
                        .parse::<tc_ir::Id>()
                        .map_err(tc_error::TCError::bad_request)?;

                    if let Some(member) = instance.members().get(&name) {
                        path = &path[1..];
                        diagnostic = path;
                        if observe_member && observes_member(member, path) {
                            return Ok(Selected::Member(Cow::Borrowed(member), String::new()));
                        }

                        state = Some(member);
                        continue;
                    }

                    match instance_member(instance, txn, &name).await? {
                        OwnedMember::Parent => {
                            diagnostic = path;
                            state = Some(instance.parent());
                        }
                        OwnedMember::State(member) => {
                            path = &path[1..];
                            if path.is_empty() && observe_member {
                                return Ok(Selected::Member(Cow::Owned(member), String::new()));
                            }

                            return Ok(Selected::Native(
                                Cow::Owned(member),
                                path.to_vec(),
                                path_string(path),
                            ));
                        }
                        OwnedMember::Method(scope, definition) => {
                            if path.len() != 1 {
                                return Err(tc_error::TCError::not_found(path_string(path)));
                            }

                            return Ok(Selected::Method(
                                Box::new(BoundMethod {
                                    subject: move || {
                                        State::from(Object::Instance(instance.clone()))
                                    },
                                    definition: Cow::Owned(definition),
                                    scope: Some(scope),
                                }),
                                "Class method".into(),
                            ));
                        }
                    }
                }
                StructuralStep::Native => {
                    return Ok(Selected::Native(
                        Cow::Borrowed(state.expect("selected native owner")),
                        path.to_vec(),
                        path_string(diagnostic),
                    ));
                }
            }
        }
    }

    async fn get(self, txn: &Txn, key: Scalar) -> tc_error::TCResult<State<Txn>> {
        match self.select(txn, true).await? {
            Selected::Member(state, _) => Ok(state.into_owned()),
            Selected::Native(state, path, diagnostic) => {
                let handler = state
                    .route(&path)
                    .ok_or_else(|| tc_error::TCError::not_found(diagnostic.clone()))?;

                let get = handler.get().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Get, diagnostic)
                })?;

                get(txn, key).await
            }
            Selected::Method(method, path) => {
                let get = method.get().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Get, path)
                })?;

                get(txn, key).await
            }
        }
    }

    async fn put(self, txn: &Txn, key: Scalar, value: State<Txn>) -> tc_error::TCResult<()> {
        match self.select(txn, false).await? {
            Selected::Member(_, path) => Err(tc_error::TCError::method_not_allowed(
                tc_ir::Method::Put,
                path,
            )),
            Selected::Native(state, path, diagnostic) => {
                let handler = state
                    .route(&path)
                    .ok_or_else(|| tc_error::TCError::not_found(diagnostic.clone()))?;

                let put = handler.put().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Put, diagnostic)
                })?;

                put(txn, key, value).await
            }
            Selected::Method(method, path) => {
                let put = method.put().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Put, path)
                })?;

                put(txn, key, value).await
            }
        }
    }

    async fn post(self, txn: &Txn, params: Map<State<Txn>>) -> tc_error::TCResult<State<Txn>> {
        match self.select(txn, false).await? {
            Selected::Member(_, path) => Err(tc_error::TCError::method_not_allowed(
                tc_ir::Method::Post,
                path,
            )),
            Selected::Native(state, path, diagnostic) => {
                let handler = state
                    .route(&path)
                    .ok_or_else(|| tc_error::TCError::not_found(diagnostic.clone()))?;

                let post = handler.post().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Post, diagnostic)
                })?;

                post(txn, params).await
            }
            Selected::Method(method, path) => {
                let post = method.post().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Post, path)
                })?;

                post(txn, params).await
            }
        }
    }

    async fn delete(self, txn: &Txn, key: Scalar) -> tc_error::TCResult<()> {
        match self.select(txn, false).await? {
            Selected::Member(_, path) => Err(tc_error::TCError::method_not_allowed(
                tc_ir::Method::Delete,
                path,
            )),
            Selected::Native(state, path, diagnostic) => {
                let handler = state
                    .route(&path)
                    .ok_or_else(|| tc_error::TCError::not_found(diagnostic.clone()))?;

                let delete = handler.delete().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Delete, diagnostic)
                })?;

                delete(txn, key).await
            }
            Selected::Method(method, path) => {
                let delete = method.delete().ok_or_else(|| {
                    tc_error::TCError::method_not_allowed(tc_ir::Method::Delete, path)
                })?;

                delete(txn, key).await
            }
        }
    }
}

impl<'a, Txn: OpExecutor> Handler<'a, State<Txn>> for InstanceHandler<'a, Txn> {
    fn get<'txn>(self: Box<Self>) -> Option<GetHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| Box::pin((*self).get(txn, key))))
    }

    fn put<'txn>(self: Box<Self>) -> Option<PutHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key, value| {
            Box::pin((*self).put(txn, key, value))
        }))
    }

    fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, params| {
            Box::pin((*self).post(txn, params))
        }))
    }

    fn delete<'txn>(self: Box<Self>) -> Option<DeleteHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| Box::pin((*self).delete(txn, key))))
    }
}

fn path_string(path: &[PathSegment]) -> String {
    path.iter().fold(String::new(), |mut path, segment| {
        path.push('/');
        path.push_str(segment.as_str());
        path
    })
}

// Both borrowed routing and transaction-dependent Class lookup use these same
// structural choices. Only Class ancestry resolution needs an asynchronous step.
enum StructuralStep<'a, Txn: tc_collection::StorageContext> {
    Parent(&'a State<Txn>),
    Child(&'a State<Txn>),
    Member(&'a State<Txn>),
    Instance(&'a ClassInstance<Txn>),
    Native,
}

fn observes_member<Txn: tc_collection::StorageContext>(
    member: &State<Txn>,
    suffix: &[PathSegment],
) -> bool {
    suffix.is_empty() && !matches!(member, State::Chain(_) | State::Collection(_))
}

fn structural_step<'a, Txn: tc_collection::StorageContext>(
    state: &'a State<Txn>,
    path: &[PathSegment],
) -> StructuralStep<'a, Txn> {
    match &state {
        State::Object(object) => match object.as_ref() {
            Object::Instance(instance) if path.is_empty() => {
                StructuralStep::Parent(instance.parent())
            }
            Object::Instance(instance) => StructuralStep::Instance(instance),
            Object::Class(_) => StructuralStep::Native,
        },
        State::Map(members) => {
            let Some((name, suffix)) = path.split_first() else {
                return StructuralStep::Native;
            };

            let Some(member) = members.get(name.as_str()) else {
                return StructuralStep::Native;
            };

            if observes_member(member, suffix) {
                StructuralStep::Member(member)
            } else {
                StructuralStep::Child(member)
            }
        }
        _ => StructuralStep::Native,
    }
}

impl<Txn> Route<State<Txn>> for State<Txn>
where
    Txn: OpExecutor,
{
    fn route<'a>(&'a self, path: &[PathSegment]) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>> {
        let mut state = self;
        let mut remaining = path;
        loop {
            match structural_step(state, remaining) {
                StructuralStep::Parent(parent) => state = parent,
                StructuralStep::Child(member) => {
                    state = member;
                    remaining = &remaining[1..];
                }
                StructuralStep::Member(member) => {
                    return Some(Box::new(MemberValue(move || member.clone())));
                }
                StructuralStep::Instance(instance) => return route_instance(instance, remaining),
                StructuralStep::Native => {
                    return match &state {
                        State::Collection(collection) => collection.route(remaining),
                        State::Chain(chain) => chain.route(remaining),
                        State::Object(object) => match object.as_ref() {
                            Object::Class(class) => class.route(remaining),
                            Object::Instance(_) => unreachable!("instance selected above"),
                        },
                        State::Value(value) => match (value, remaining) {
                            (Value::String(text), [method]) if method.as_str() == "concat" => {
                                Some(Box::new(StringConcat(text)))
                            }
                            (Value::String(text), [method]) if method.as_str() == "render" => {
                                Some(Box::new(Render(text)))
                            }
                            _ => value.route(remaining),
                        },
                        State::Op(_) | State::Ref(_) => None,
                        State::Map(_) => MapRoute(state).handler(remaining),
                        State::Tuple(_) => TupleRoute(state).handler(remaining),
                    };
                }
            }
        }
    }
}

macro_rules! route_handler {
    ($handler:ident, $subject:expr) => {
        Some(Box::new($handler($subject)) as Box<dyn Handler<'_, State<Txn>>>)
    };
}

struct MemberValue<F>(F);

impl<'a, Txn, F> Handler<'a, State<Txn>> for MemberValue<F>
where
    Txn: OpExecutor,
    F: FnOnce() -> State<Txn> + Send + 'a,
{
    fn get<'txn>(self: Box<Self>) -> Option<GetHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_, _| {
            Box::pin(async move { Ok((self.0)()) })
        }))
    }
}

/// Route a scalar application attribute, constructing its native `$self` only
/// when binding an operation definition. Operation references evaluate on GET;
/// other references remain literal values. Native map observations keep their
/// own value-returning semantics.
pub fn route_scalar<'a, Txn: OpExecutor>(
    scalar: &'a Scalar,
    subject: impl FnOnce() -> State<Txn> + Send + 'a,
) -> Box<dyn Handler<'a, State<Txn>> + 'a> {
    match scalar {
        Scalar::Op(definition) => Box::new(BoundMethod {
            subject,
            definition: Cow::Borrowed(definition),
            scope: None,
        }),
        Scalar::Ref(reference) => match reference.as_ref() {
            tc_ir::TCRef::Op(op) => Box::new(RefHandler(op)),
            _ => Box::new(MemberValue(move || State::from(scalar.clone()))),
        },
        value => Box::new(MemberValue(move || State::from(value.clone()))),
    }
}

struct RefHandler<'a>(&'a tc_ir::OpRef);

impl<'a, Txn: OpExecutor> Handler<'a, State<Txn>> for RefHandler<'a> {
    fn get<'txn>(self: Box<Self>) -> Option<GetHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, _key| {
            Box::pin(async move {
                super::resolve_ref(tc_ir::TCRef::Op(self.0.clone()), txn, None).await
            })
        }))
    }
}

/// An immutable operation definition bound to its native `$self` value.
struct BoundMethod<'a, Txn, F> {
    subject: F,
    definition: Cow<'a, OpDef>,
    scope: Option<Txn>,
}

impl<Txn: OpExecutor, F: FnOnce() -> State<Txn>> BoundMethod<'_, Txn, F> {
    async fn invoke(self, txn: &Txn, args: State<Txn>) -> tc_error::TCResult<State<Txn>> {
        let subject = std::sync::Arc::new((self.subject)());
        self.scope
            .as_ref()
            .unwrap_or(txn)
            .execute_op(self.definition.into_owned(), args, Some(subject))
            .await
    }
}

impl<'a, Txn, F> Handler<'a, State<Txn>> for BoundMethod<'a, Txn, F>
where
    Txn: OpExecutor,
    F: FnOnce() -> State<Txn> + Send + 'a,
{
    fn get<'txn>(self: Box<Self>) -> Option<GetHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        matches!(self.definition.as_ref(), OpDef::Get(_)).then(|| {
            Box::new(move |txn, key| {
                Box::pin((*self).invoke(txn, State::from(key)))
                    as tc_ir::HandlerFuture<'a, State<Txn>>
            }) as GetHandler<'a, 'txn, State<Txn>>
        })
    }

    fn put<'txn>(self: Box<Self>) -> Option<PutHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        matches!(self.definition.as_ref(), OpDef::Put(_)).then(|| {
            Box::new(move |txn, key, value| {
                Box::pin(async move {
                    (*self)
                        .invoke(txn, State::Tuple(vec![State::from(key), value]))
                        .await
                        .map(|_| ())
                }) as tc_ir::HandlerFuture<'a, ()>
            }) as PutHandler<'a, 'txn, State<Txn>>
        })
    }

    fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        matches!(self.definition.as_ref(), OpDef::Post(_)).then(|| {
            Box::new(move |txn, params| {
                Box::pin((*self).invoke(txn, State::Map(params)))
                    as tc_ir::HandlerFuture<'a, State<Txn>>
            }) as PostHandler<'a, 'txn, State<Txn>>
        })
    }

    fn delete<'txn>(self: Box<Self>) -> Option<DeleteHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        matches!(self.definition.as_ref(), OpDef::Delete(_)).then(|| {
            Box::new(move |txn, key| {
                Box::pin(async move { (*self).invoke(txn, State::from(key)).await.map(|_| ()) })
                    as tc_ir::HandlerFuture<'a, ()>
            }) as DeleteHandler<'a, 'txn, State<Txn>>
        })
    }
}

struct TupleRoute<'a, Txn: tc_collection::StorageContext>(&'a State<Txn>);
struct MapRoute<'a, Txn: tc_collection::StorageContext>(&'a State<Txn>);

impl<'a, Txn: OpExecutor> MapRoute<'a, Txn> {
    fn handler(self, path: &[PathSegment]) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>> {
        let [method] = path else { return None };
        match method.as_str() {
            "len" => route_handler!(Length, self.0),
            "get" => route_handler!(Lookup, self.0),
            "reduce" | "fold" => route_handler!(Fold, self.0),
            _ => None,
        }
    }
}

impl<'a, Txn: OpExecutor> TupleRoute<'a, Txn> {
    fn handler(self, path: &[PathSegment]) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>> {
        let [method] = path else { return None };
        match method.as_str() {
            "len" => route_handler!(Length, self.0),
            "get" => route_handler!(Lookup, self.0),
            "reduce" | "fold" => route_handler!(Fold, self.0),
            "slice" => route_handler!(Slice, self.0),
            "head" => route_handler!(Head, self.0),
            "tail" => route_handler!(Tail, self.0),
            "concat" => route_handler!(Concat, self.0),
            _ => None,
        }
    }
}

macro_rules! native_handler {
    ($handler:ident, $execute:ident) => {
        struct $handler<'a, Txn: OpExecutor>(&'a State<Txn>);

        impl<'a, Txn: OpExecutor> Handler<'a, State<Txn>> for $handler<'a, Txn> {
            fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, State<Txn>>>
            where
                'txn: 'a,
            {
                Some(Box::new(move |txn, params| {
                    Box::pin($execute(self.0, txn, params))
                }))
            }
        }
    };
}

native_handler!(Length, length);

native_handler!(Head, head);

native_handler!(Tail, tail);

native_handler!(Slice, slice);

native_handler!(Concat, concat);

native_handler!(Lookup, get);

native_handler!(Fold, fold);

async fn length<Txn: OpExecutor>(
    subject: &State<Txn>,
    _: &Txn,
    _: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    Ok(State::from(Value::Number(number_general::Number::from(
        match subject {
            State::Tuple(items) => items.len(),
            State::Map(items) => items.len(),
            _ => {
                return Err(tc_error::TCError::bad_request(
                    "expected tuple or map for len",
                ))
            }
        } as u64,
    ))))
}

async fn head<Txn: OpExecutor>(
    subject: &State<Txn>,
    _: &Txn,
    _: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    items(Cow::Borrowed(subject), "head")?
        .next()
        .ok_or_else(|| tc_error::TCError::bad_request("cannot take head of empty tuple"))
}

async fn tail<Txn: OpExecutor>(
    subject: &State<Txn>,
    _: &Txn,
    _: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    Ok(State::Tuple(
        items(Cow::Borrowed(subject), "tail")?.skip(1).collect(),
    ))
}

async fn slice<Txn: OpExecutor>(
    subject: &State<Txn>,
    _: &Txn,
    mut params: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    let items = items(Cow::Borrowed(subject), "slice")?;
    let len = items.len() as i64;
    let mut start = i64::from(
        IntType::I64
            .try_cast(number(&take(&mut params, "start")?, "start")?)
            .map_err(tc_error::TCError::bad_request)?,
    );

    let mut stop = i64::from(
        IntType::I64
            .try_cast(number(&take(&mut params, "stop")?, "stop")?)
            .map_err(tc_error::TCError::bad_request)?,
    );

    if start < 0 {
        start += len;
    }

    if stop < 0 {
        stop += len;
    }

    start = start.clamp(0, len);
    stop = stop.clamp(start, len);
    Ok(State::Tuple(
        items
            .into_iter()
            .skip(start as usize)
            .take((stop - start) as usize)
            .collect(),
    ))
}

async fn concat<Txn: OpExecutor>(
    subject: &State<Txn>,
    _: &Txn,
    mut params: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    let right = take(&mut params, "r")?;
    let mut left = items(Cow::Borrowed(subject), "concat")?.collect::<Vec<_>>();
    left.extend(items(Cow::Owned(right), "concat")?);
    Ok(State::Tuple(left))
}

struct StringConcat<'a>(&'a str);

impl<'a, Txn: OpExecutor> Handler<'a, State<Txn>> for StringConcat<'a> {
    fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, mut params| {
            Box::pin(async move {
                let right = take(&mut params, "r")?;
                let right = string(&right).ok_or_else(|| {
                    tc_error::TCError::bad_request("expected string concat parameter r")
                })?;
                let limit = txn.materialized_text_bytes();
                if self
                    .0
                    .len()
                    .checked_add(right.len())
                    .is_none_or(|len| len > limit)
                {
                    return Err(tc_error::TCError::bad_request(format!(
                        "concatenated text exceeds {limit} bytes"
                    )));
                }

                Ok(State::from(Value::String([self.0, right].concat())))
            })
        }))
    }
}

struct Render<'a>(&'a str);

impl<'a, Txn: OpExecutor> Handler<'a, State<Txn>> for Render<'a> {
    fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, params| {
            Box::pin(async move {
                let params = params
                    .iter()
                    .map(|(key, state)| Ok((key, value(state, key.as_str())?)))
                    .collect::<tc_error::TCResult<Vec<_>>>()?;

                tc_value::string::render(self.0, params, txn.materialized_text_bytes())
                    .map(|rendered| State::from(Value::String(rendered)))
                    .map_err(tc_error::TCError::bad_request)
            })
        }))
    }
}

async fn get<Txn: OpExecutor>(
    subject: &State<Txn>,
    _: &Txn,
    mut params: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    lookup(subject, value(&take(&mut params, "i")?, "i")?)
}

async fn fold<Txn: OpExecutor>(
    subject: &State<Txn>,
    txn: &Txn,
    mut params: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    let item_name_state = take(&mut params, "item_name")?;
    let name = string(&item_name_state)
        .ok_or_else(|| tc_error::TCError::bad_request("expected item_name to be a string"))?;

    let item_name: tc_ir::Id = name
        .parse()
        .map_err(|error| tc_error::TCError::bad_request(format!("invalid item_name: {error}")))?;

    let op_state = take(&mut params, "op")?;
    let op = match op_state {
        State::Op(op) => op,
        _ => return Err(tc_error::TCError::bad_request("expected op to be an OpDef")),
    };

    let mut state = take(&mut params, "value")?;
    let receiver = std::sync::Arc::new(subject.clone());
    for item in items(Cow::Borrowed(subject), "fold")? {
        let mut call = state_params(state)?;
        match call.entry(item_name.clone()) {
            Entry::Vacant(entry) => {
                entry.insert(item);
            }
            Entry::Occupied(_) => {
                return Err(tc_error::TCError::bad_request(format!(
                    "fold item binding ${item_name} conflicts with an accumulator key"
                )));
            }
        }

        state = txn
            .execute_op(
                op.clone(),
                State::Map(call),
                Some(std::sync::Arc::clone(&receiver)),
            )
            .await?;
    }

    Ok(state)
}

fn take<Txn: tc_collection::StorageContext>(
    params: &mut Map<State<Txn>>,
    name: &str,
) -> tc_error::TCResult<State<Txn>> {
    params
        .remove(name)
        .ok_or_else(|| tc_error::TCError::bad_request(format!("missing {name} parameter")))
}

fn value<'a, Txn: tc_collection::StorageContext>(
    state: &'a State<Txn>,
    name: &str,
) -> tc_error::TCResult<&'a Value> {
    <&Value>::try_cast_from(state, |_| {
        tc_error::TCError::bad_request(format!("expected {name} to be a scalar value"))
    })
}

fn number<Txn: tc_collection::StorageContext>(
    state: &State<Txn>,
    name: &str,
) -> tc_error::TCResult<number_general::Number> {
    number_general::Number::opt_cast_from(value(state, name)?)
        .ok_or_else(|| tc_error::TCError::bad_request(format!("expected {name} to be a number")))
}

fn string<Txn: tc_collection::StorageContext>(state: &State<Txn>) -> Option<&str> {
    <&str>::opt_cast_from(<&Value>::opt_cast_from(state)?)
}

fn tuple_index(index: number_general::Number) -> tc_error::TCResult<usize> {
    let index = UIntType::U64
        .try_cast(index)
        .map_err(tc_error::TCError::bad_request)?;

    usize::try_from(u64::from(index)).map_err(tc_error::TCError::bad_request)
}

fn lookup<Txn: tc_collection::StorageContext>(
    state: &State<Txn>,
    key: &Value,
) -> tc_error::TCResult<State<Txn>> {
    match (&state, key) {
        (State::Tuple(items), Value::Number(index)) => {
            let index = tuple_index(*index)?;
            return items
                .get(index)
                .cloned()
                .ok_or_else(|| tc_error::TCError::bad_request("tuple index out of bounds"));
        }
        (State::Map(map), Value::String(key)) => {
            return map
                .get(&key.parse::<tc_ir::Id>().map_err(|error| {
                    tc_error::TCError::bad_request(format!("invalid map key: {error}"))
                })?)
                .cloned()
                .ok_or_else(|| tc_error::TCError::bad_request("map key not found"));
        }

        _ => {}
    }

    Err(tc_error::TCError::bad_request("invalid native lookup"))
}

fn state_params<Txn: tc_collection::StorageContext>(
    state: State<Txn>,
) -> tc_error::TCResult<Map<State<Txn>>> {
    match state {
        State::Map(map) => Ok(map),
        state @ (State::Value(_) | State::Op(_) | State::Ref(_)) => {
            Ok([("state".parse().expect("static state id"), state)]
                .into_iter()
                .collect())
        }
        _ => Err(tc_error::TCError::bad_request(
            "expected map for reduce state",
        )),
    }
}

#[cfg(test)]
#[path = "../tests/unit/route.rs"]
mod tests;
