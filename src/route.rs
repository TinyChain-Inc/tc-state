//! Native public routing for universal state and user-defined objects.

use std::borrow::Cow;
use std::collections::btree_map::Entry;
use std::fmt;

use number_general::{IntType, NumberClass, UIntType};
use pathlink::{Path, PathSegment};
use safecast::TryCastFrom;
use tc_ir::{
    DeleteHandler, GetHandler, Handler, HandlerFuture, Map, Method, OpDef, PostHandler, PutHandler,
    Route, Scalar,
};
use tc_value::{string::TCStringExt, Value};

use super::{state::items, ClassDef, ClassInstance, Object, OpExecutor, State};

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

async fn instance_member<Txn: OpExecutor>(
    instance: &ClassInstance<Txn>,
    txn: &Txn,
    name: &tc_ir::Id,
) -> tc_error::TCResult<Option<(Scalar, Txn)>> {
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
            return Ok(Some((value.clone(), scope)));
        }

        let Some(superclass) = class.user_defined_superclass() else {
            return Ok(None);
        };

        ancestry
            .check_next(superclass)
            .map_err(tc_error::TCError::bad_request)?;

        (class, scope) = txn.resolve_class(superclass).await?;
    }
}

impl<'a, Txn: OpExecutor> InstanceHandler<'a, Txn> {
    async fn call<R>(
        self,
        txn: &Txn,
        method: Method,
        invoke: impl for<'h> FnOnce(
            Box<dyn Handler<'h, State<Txn>> + 'h>,
            &'h Txn,
        ) -> Option<HandlerFuture<'h, R>>,
    ) -> tc_error::TCResult<R> {
        let mut instance = self.instance;
        let mut path = self.path.as_slice();
        let mut diagnostic;

        loop {
            let name = &path[0];
            let state = if let Some(member) = instance.members().get(name.as_str()) {
                path = &path[1..];
                diagnostic = path;
                if method == Method::Get && observes_member(member, path) {
                    let handler = Box::new(ReadValue(|| Cow::Borrowed(member)));
                    return call_handler(
                        Some(handler),
                        txn,
                        method,
                        diagnostic_path(&Path::from(diagnostic)),
                        invoke,
                    )
                    .await;
                }

                member
            } else {
                match instance_member(instance, txn, name).await? {
                    Some((Scalar::Op(definition), scope)) => {
                        if path.len() != 1 {
                            return Err(tc_error::TCError::not_found(Path::from(path)));
                        }

                        let handler = Box::new(BoundMethod {
                            subject: move || State::from(Object::Instance(instance.clone())),
                            definition: Cow::Owned(definition),
                            scope: Some(scope),
                        });

                        return call_handler(Some(handler), txn, method, "Class method", invoke)
                            .await;
                    }
                    Some((member, _)) => {
                        path = &path[1..];
                        let member = State::from(member);
                        let handler = if path.is_empty() && method == Method::Get {
                            Some(Box::new(ReadValue(move || Cow::Owned(member)))
                                as Box<dyn Handler<'_, _>>)
                        } else {
                            member.route(path)
                        };

                        return call_handler(
                            handler,
                            txn,
                            method,
                            diagnostic_path(&Path::from(path)),
                            invoke,
                        )
                        .await;
                    }
                    None => {
                        diagnostic = path;
                        instance.parent()
                    }
                }
            };

            let (state, remaining) = descend(state, path);
            path = remaining;
            if let State::Object(object) = state {
                if let Object::Instance(nested) = object.as_ref() {
                    instance = nested;
                    continue;
                }
            }

            return call_handler(
                route_leaf(state, path),
                txn,
                method,
                diagnostic_path(&Path::from(diagnostic)),
                invoke,
            )
            .await;
        }
    }
}

async fn call_handler<'a, Txn: OpExecutor, R>(
    handler: Option<Box<dyn Handler<'a, State<Txn>> + 'a>>,
    txn: &'a Txn,
    method: Method,
    diagnostic: impl fmt::Display,
    invoke: impl FnOnce(Box<dyn Handler<'a, State<Txn>> + 'a>, &'a Txn) -> Option<HandlerFuture<'a, R>>,
) -> tc_error::TCResult<R> {
    let handler = handler.ok_or_else(|| tc_error::TCError::not_found(&diagnostic))?;
    let future = invoke(handler, txn)
        .ok_or_else(|| tc_error::TCError::method_not_allowed(method, diagnostic))?;

    future.await
}

impl<'a, Txn: OpExecutor> Handler<'a, State<Txn>> for InstanceHandler<'a, Txn> {
    fn get<'txn>(self: Box<Self>) -> Option<GetHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(self.call(txn, Method::Get, |handler, txn| {
                handler.get().map(|get| get(txn, key))
            }))
        }))
    }

    fn put<'txn>(self: Box<Self>) -> Option<PutHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key, value| {
            Box::pin(self.call(txn, Method::Put, |handler, txn| {
                handler.put().map(|put| put(txn, key, value))
            }))
        }))
    }

    fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, params| {
            Box::pin(self.call(txn, Method::Post, |handler, txn| {
                handler.post().map(|post| post(txn, params))
            }))
        }))
    }

    fn delete<'txn>(self: Box<Self>) -> Option<DeleteHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(self.call(txn, Method::Delete, |handler, txn| {
                handler.delete().map(|delete| delete(txn, key))
            }))
        }))
    }
}

fn diagnostic_path<'a>(path: &'a Path<'_>) -> &'a (dyn fmt::Display + Sync) {
    if path.is_empty() {
        &""
    } else {
        path
    }
}

fn observes_member<Txn: tc_collection::StorageContext>(
    member: &State<Txn>,
    suffix: &[PathSegment],
) -> bool {
    suffix.is_empty() && !matches!(member, State::Chain(_) | State::Collection(_))
}

// Follow borrowed structure without growing the call stack. Leave exact map
// observations at their owner so they remain read-only native handlers.
fn descend<'a, 'p, Txn: tc_collection::StorageContext>(
    mut state: &'a State<Txn>,
    mut path: &'p [PathSegment],
) -> (&'a State<Txn>, &'p [PathSegment]) {
    loop {
        match state {
            State::Object(object) if path.is_empty() => {
                let Object::Instance(instance) = object.as_ref() else {
                    break;
                };

                state = instance.parent();
            }
            State::Map(members) => {
                let Some((name, suffix)) = path.split_first() else {
                    break;
                };

                let Some(member) = members.get(name.as_str()) else {
                    break;
                };

                if observes_member(member, suffix) {
                    break;
                }

                state = member;
                path = suffix;
            }
            _ => break,
        }
    }

    (state, path)
}

fn route_leaf<'a, Txn: OpExecutor>(
    state: &'a State<Txn>,
    path: &[PathSegment],
) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>> {
    match state {
        State::Map(_) | State::Tuple(_) | State::Scalar(Scalar::Value(Value::Tuple(_)))
            if path.is_empty() =>
        {
            Some(Box::new(ReadValue(|| Cow::Borrowed(state))))
        }
        State::Collection(collection) => collection.route(path),
        State::Chain(chain) => chain.route(path),
        State::Object(object) => object.route(path),
        State::Scalar(Scalar::Value(value)) => match (value, path) {
            (Value::String(text), [method]) if method.as_str() == "concat" => {
                Some(Box::new(StringConcat(text)))
            }
            (Value::String(text), [method]) if method.as_str() == "render" => {
                Some(Box::new(Render(text)))
            }
            _ => value.route(path),
        },
        State::Scalar(_) => None,
        State::Map(members) => {
            if let [name] = path {
                if let Some(member) = members.get(name.as_str()) {
                    if observes_member(member, &[]) {
                        return Some(Box::new(ReadValue(move || Cow::Borrowed(member))));
                    }
                }
            }

            MapRoute(state).handler(path)
        }
        State::Tuple(_) => TupleRoute(state).handler(path),
    }
}

impl<Txn: OpExecutor> Route<State<Txn>> for State<Txn> {
    fn route<'a>(&'a self, path: &[PathSegment]) -> Option<Box<dyn Handler<'a, State<Txn>> + 'a>> {
        let (state, remaining) = descend(self, path);
        route_leaf(state, remaining)
    }
}

macro_rules! route_handler {
    ($handler:ident, $subject:expr) => {
        Some(Box::new($handler($subject)) as Box<dyn Handler<'_, State<Txn>>>)
    };
}

struct ReadValue<F>(F);

impl<'a, Txn, F> Handler<'a, State<Txn>> for ReadValue<F>
where
    Txn: OpExecutor,
    F: FnOnce() -> Cow<'a, State<Txn>> + Send + 'a,
{
    fn get<'txn>(self: Box<Self>) -> Option<GetHandler<'a, 'txn, State<Txn>>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_, key| {
            Box::pin(async move {
                let state = (self.0)();
                match (state.as_ref(), key) {
                    (_, Scalar::Value(Value::None)) => Ok(state.into_owned()),
                    (State::Map(map), Scalar::Value(Value::String(key))) => {
                        let id: tc_ir::Id = key.parse().map_err(tc_error::TCError::bad_request)?;
                        map.get(&id)
                            .cloned()
                            .ok_or_else(|| tc_error::TCError::bad_request("map key not found"))
                    }
                    (State::Tuple(items), Scalar::Value(Value::Number(i))) => tuple_item(items, i),
                    (
                        State::Scalar(Scalar::Value(Value::Tuple(items))),
                        Scalar::Value(Value::Number(i)),
                    ) => tuple_item(items, i).map(State::from),
                    (
                        State::Map(_)
                        | State::Tuple(_)
                        | State::Scalar(Scalar::Value(Value::Tuple(_))),
                        _,
                    ) => Err(tc_error::TCError::bad_request("invalid native lookup")),
                    _ => Ok(state.into_owned()),
                }
            })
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
            _ => Box::new(ReadValue(move || Cow::Owned(State::from(scalar.clone())))),
        },
        value => Box::new(ReadValue(move || Cow::Owned(State::from(value.clone())))),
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
native_handler!(Fold, fold);

async fn length<Txn: OpExecutor>(
    subject: &State<Txn>,
    _: &Txn,
    mut params: Map<State<Txn>>,
) -> tc_error::TCResult<State<Txn>> {
    let expected = params.remove("expected");
    let len = match subject {
        State::Tuple(items) => items.len(),
        State::Map(items) if expected.is_none() => items.len(),
        _ => {
            return Err(tc_error::TCError::bad_request(
                "expected tuple or map for len",
            ));
        }
    };

    if let Some(expected) = expected {
        let expected = tuple_index(number(&expected, "expected")?)?;
        if len != expected {
            return Err(tc_error::TCError::bad_request(format!(
                "expected tuple length {expected}, got {len}"
            )));
        }
    }

    Ok(State::from(Value::from(len as u64)))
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
        Some(Box::new(move |_, mut params| {
            Box::pin(async move {
                let right = take(&mut params, "r")?;
                let right = string(&right).ok_or_else(|| {
                    tc_error::TCError::bad_request("expected string concat parameter r")
                })?;

                self.0
                    .concat_checked(right)
                    .map(|text| State::from(Value::String(text)))
                    .ok_or_else(|| {
                        tc_error::TCError::bad_request("concatenated text exceeds the output limit")
                    })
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
        Some(Box::new(move |_, params| {
            Box::pin(async move {
                let params = params
                    .iter()
                    .map(|(key, state)| Ok((key, value(state, key.as_str())?)))
                    .collect::<tc_error::TCResult<Vec<_>>>()?;

                self.0
                    .render(params)
                    .map(|rendered| State::from(Value::String(rendered)))
                    .map_err(tc_error::TCError::bad_request)
            })
        }))
    }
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
        State::Scalar(Scalar::Op(op)) => op,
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

fn tuple_item<T: Clone>(items: &[T], index: number_general::Number) -> tc_error::TCResult<T> {
    items
        .get(tuple_index(index)?)
        .cloned()
        .ok_or_else(|| tc_error::TCError::bad_request("tuple index out of bounds"))
}

fn state_params<Txn: tc_collection::StorageContext>(
    state: State<Txn>,
) -> tc_error::TCResult<Map<State<Txn>>> {
    match state {
        State::Map(map) => Ok(map),
        state @ State::Scalar(_) => Ok([("state".parse().expect("static state id"), state)]
            .into_iter()
            .collect()),
        _ => Err(tc_error::TCError::bad_request(
            "expected map for reduce state",
        )),
    }
}

#[cfg(test)]
#[path = "../tests/unit/route.rs"]
mod tests;
