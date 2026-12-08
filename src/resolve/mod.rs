use std::borrow::Cow;
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use pathlink::Link;
use safecast::{CastInto, TryCastFrom};
use tc_collection::{tensor::Tensor, TensorType};
use tc_error::{TCError, TCResult};
use tc_ir::{
    After, Cond, ForEach, Id, Map, OpDef, OpRef, Public, Scalar, ScalarRoutes, Subject, TCRef,
    While,
};
use tc_value::{class::NativeClass, Value};

use super::{
    state::{items, Items},
    OpExecutor, State,
};

enum Target<'a, Txn: OpExecutor> {
    Link(Link),
    Borrowed(&'a State<Txn>, pathlink::PathBuf),
}

impl<'a, Txn: OpExecutor> Target<'a, Txn> {
    fn new(
        subject: Subject,
        values: &'a HashMap<Id, State<Txn>>,
        receiver: Option<&'a State<Txn>>,
    ) -> TCResult<Self> {
        Ok(match subject {
            Subject::Link(link) => Self::Link(link),
            Subject::Ref(id, suffix) if id.as_str() == "self" => Self::Borrowed(
                receiver.ok_or_else(|| TCError::bad_request("OpDef has $self but no scope"))?,
                suffix,
            ),
            Subject::Ref(id, suffix) => Self::Borrowed(
                values
                    .get(id.as_str())
                    .ok_or_else(|| TCError::not_found(format!("unknown id ${}", id.as_str())))?,
                suffix,
            ),
        })
    }
}

enum Frame<'a, Txn: OpExecutor> {
    Tuple(std::vec::IntoIter<Scalar>, Vec<State<Txn>>),
    Map(
        std::collections::btree_map::IntoIter<Id, Scalar>,
        Id,
        Map<State<Txn>>,
    ),
    Get(Target<'a, Txn>),
    Delete(Target<'a, Txn>),
    PutKey(Target<'a, Txn>, Scalar),
    PutValue(Target<'a, Txn>, Scalar),
    TensorKey(Scalar),
    TensorValue(State<Txn>),
    Post(Target<'a, Txn>),
    Cond(Scalar, Scalar),
    After(Scalar),
    WhileCond(Scalar, Scalar),
    WhileClosure(OpDef, Scalar),
    WhileState(OpDef, OpDef),
    WhileTest(OpDef, OpDef, State<Txn>),
    ForItems(Scalar, Id),
    ForOp(Items<'static, Txn>, Id),
}

// The explicit Send contract breaks trait-inference cycles through OpExecutor.
#[expect(
    clippy::manual_async_fn,
    reason = "async fn hides the required Send contract"
)]
pub fn resolve_scalar<'a, Txn>(
    scalar: Scalar,
    values: &'a HashMap<Id, State<Txn>>,
    txn: &'a Txn,
    subject: Option<&'a Arc<State<Txn>>>,
) -> impl Future<Output = TCResult<State<Txn>>> + Send + 'a
where
    Txn: OpExecutor,
{
    async move {
        let mut frames = Vec::new();
        let mut current = scalar;
        let receiver = subject.map(Arc::as_ref);
        loop {
            frames.try_reserve(2).map_err(|err| {
                TCError::internal(format!("cannot reserve resolution frames: {err}"))
            })?;

            let mut value = match current {
                Scalar::Value(value) => State::from(value),
                Scalar::Op(op) => State::Scalar(Scalar::Op(capture_op(op, values)?)),
                Scalar::Tuple(items) => {
                    let mut remaining = items.into_iter();
                    if let Some(next) = remaining.next() {
                        frames.push(Frame::Tuple(remaining, Vec::new()));
                        current = next;
                        continue;
                    }

                    State::Tuple(Vec::new())
                }
                Scalar::Map(items) => {
                    let mut remaining = items.into_iter();
                    if let Some((key, next)) = remaining.next() {
                        frames.push(Frame::Map(remaining, key, Map::new()));
                        current = next;
                        continue;
                    }

                    State::Map(Map::new())
                }
                Scalar::Ref(reference) => match *reference {
                    TCRef::Id(id) if id.as_str() == "self" => receiver
                        .cloned()
                        .ok_or_else(|| TCError::bad_request("OpDef has $self but no scope"))?,
                    TCRef::Id(id) => values.get(id.as_str()).cloned().ok_or_else(|| {
                        TCError::not_found(format!("unknown id ${}", id.as_str()))
                    })?,
                    TCRef::Op(op) => {
                        match op {
                            OpRef::Get((subject, key)) => {
                                frames.push(Frame::Get(Target::new(subject, values, receiver)?));
                                current = key;
                            }
                            OpRef::Delete((subject, key)) => {
                                frames.push(Frame::Delete(Target::new(subject, values, receiver)?));

                                current = key;
                            }
                            OpRef::Put((subject, key, value)) => {
                                let target = Target::new(subject, values, receiver)?;
                                // Only a local Tensor literal consumes two native State arguments.
                                let frame = match &target {
                                    Target::Link(link)
                                        if link.host().is_none()
                                            && TensorType::from_path(link.path()).is_some() =>
                                    {
                                        Frame::TensorKey(value)
                                    }
                                    _ => Frame::PutKey(target, value),
                                };

                                frames.push(frame);

                                current = key;
                            }
                            OpRef::Post((subject, params)) => {
                                frames.push(Frame::Post(Target::new(subject, values, receiver)?));
                                current = Scalar::Map(params);
                            }
                        }

                        continue;
                    }
                    TCRef::Cond(cond) => {
                        let Cond {
                            cond,
                            then,
                            or_else,
                        } = *cond;

                        frames.push(Frame::Cond(then, or_else));
                        current = Scalar::from(cond);
                        continue;
                    }
                    TCRef::After(after) => {
                        let After { when, then } = *after;
                        frames.push(Frame::After(then));
                        current = when;
                        continue;
                    }
                    TCRef::While(while_ref) => {
                        let While {
                            cond,
                            closure,
                            state,
                        } = *while_ref;

                        frames.push(Frame::WhileCond(closure, state));
                        current = cond;
                        continue;
                    }
                    TCRef::ForEach(for_each) => {
                        let ForEach {
                            items,
                            op,
                            item_name,
                        } = *for_each;

                        frames.push(Frame::ForItems(op, item_name));
                        current = items;
                        continue;
                    }
                },
            };

            loop {
                let Some(frame) = frames.pop() else {
                    return Ok(value);
                };

                match frame {
                    Frame::Tuple(mut remaining, mut out) => {
                        out.push(value);
                        if let Some(next) = remaining.next() {
                            frames.push(Frame::Tuple(remaining, out));
                            current = next;
                            break;
                        }

                        value = State::Tuple(out);
                    }
                    Frame::Map(mut remaining, key, mut out) => {
                        out.insert(key, value);
                        if let Some((key, next)) = remaining.next() {
                            frames.push(Frame::Map(remaining, key, out));
                            current = next;
                            break;
                        }

                        value = State::Map(out);
                    }
                    Frame::Get(target) => {
                        let key = Scalar::try_cast_from(value, |_| {
                            TCError::bad_request("expected scalar GET key")
                        })?;

                        value = match target {
                            Target::Link(link) => get_link(txn, link, key).await?,
                            Target::Borrowed(state, suffix) => {
                                state.get(txn, suffix.as_ref(), key).await?
                            }
                        };
                    }
                    Frame::Delete(target) => {
                        let key = Scalar::try_cast_from(value, |_| {
                            TCError::bad_request("expected scalar DELETE key")
                        })?;

                        txn.check_write()?;
                        value = match target {
                            Target::Link(link) => delete_link(txn, link, key).await?,
                            Target::Borrowed(state, suffix) => {
                                state.delete(txn, suffix.as_ref(), key).await?;
                                State::default()
                            }
                        };
                    }
                    Frame::PutKey(target, next) => {
                        let key = Scalar::try_cast_from(value, |_| {
                            TCError::bad_request("expected scalar PUT key")
                        })?;

                        frames.push(Frame::PutValue(target, key));
                        current = next;
                        break;
                    }
                    Frame::PutValue(target, key) => {
                        txn.check_write()?;
                        match target {
                            Target::Link(link) if is_state_link(&link) => {
                                let routes = ScalarRoutes::<State<Txn>>::default();
                                routes.put(txn, &link.path()[1..], key, value).await?;
                            }
                            Target::Link(link) => txn.put(link, key, value).await?,
                            Target::Borrowed(state, suffix) => {
                                state.put(txn, suffix.as_ref(), key, value).await?;
                            }
                        }

                        value = State::default();
                    }
                    Frame::TensorKey(next) => {
                        frames.push(Frame::TensorValue(value));
                        current = next;
                        break;
                    }
                    Frame::TensorValue(key) => {
                        let tensor = Tensor::from_literal(txn, key, value).await?;
                        value = State::from(crate::Collection::Tensor(tensor));
                    }
                    Frame::Post(target) => {
                        let State::Map(params) = value else {
                            unreachable!("resolved POST parameter map")
                        };

                        value = match target {
                            Target::Link(link) => post_link(txn, link, params).await?,
                            Target::Borrowed(state, suffix) => {
                                state.post(txn, suffix.as_ref(), params).await?
                            }
                        };
                    }
                    Frame::After(next) => {
                        drop(value);
                        current = next;
                        break;
                    }
                    Frame::Cond(then, or_else) => {
                        let boolean = condition(value)?;

                        let next = if boolean { then } else { or_else };
                        match next {
                            Scalar::Op(op) => {
                                let params = values_to_params_for_opdef(values, &op);
                                value = txn
                                    .execute_op(op, State::Map(params), subject.cloned())
                                    .await?;
                            }
                            kind => {
                                current = kind;
                                break;
                            }
                        }
                    }
                    Frame::WhileCond(closure, state) => {
                        let cond = state_to_opdef(value)?;
                        frames.push(Frame::WhileClosure(cond, state));
                        current = closure;
                        break;
                    }
                    Frame::WhileClosure(cond, state) => {
                        let closure = state_to_opdef(value)?;
                        frames.push(Frame::WhileState(cond, closure));
                        current = state;
                        break;
                    }
                    Frame::WhileState(cond, closure) => {
                        let result = txn
                            .execute_op(
                                cond.clone(),
                                State::Map(while_params(value.clone())?),
                                subject.cloned(),
                            )
                            .await?;

                        frames.push(Frame::WhileTest(cond, closure, value));
                        value = result;
                    }
                    Frame::WhileTest(cond, closure, state) => match condition(value)? {
                        false => value = state,
                        true => {
                            value = txn
                                .execute_op(
                                    closure.clone(),
                                    State::Map(while_params(state)?),
                                    subject.cloned(),
                                )
                                .await?;

                            frames.push(Frame::WhileState(cond, closure));
                        }
                    },
                    Frame::ForItems(op, name) => {
                        let items = items(Cow::Owned(value), "for_each")?;
                        frames.push(Frame::ForOp(items, name));
                        current = op;
                        break;
                    }
                    Frame::ForOp(items, name) => {
                        let op = state_to_opdef(value)?;
                        value = State::default();
                        for item in items {
                            let mut params = Map::new();
                            params.insert(name.clone(), item);
                            value = txn
                                .execute_op(op.clone(), State::Map(params), subject.cloned())
                                .await?;
                        }
                    }
                }
            }
        }
    }
}

fn condition<Txn: tc_collection::StorageContext>(state: State<Txn>) -> TCResult<bool> {
    match state {
        State::Scalar(Scalar::Value(Value::Number(number))) => Ok(number.cast_into()),
        _ => Err(TCError::bad_request("expected a scalar boolean condition")),
    }
}

fn capture_op<Txn: OpExecutor>(op: OpDef, values: &HashMap<Id, State<Txn>>) -> TCResult<OpDef> {
    op.capture(|id| {
        values
            .get(id)
            .cloned()
            .map(|value| {
                Scalar::try_cast_from(value, |_| {
                    TCError::bad_request(format!("OpDef capture ${id} must be a scalar value"))
                })
            })
            .transpose()
    })
}

pub fn resolve_ref<Txn>(
    reference: TCRef,
    txn: &Txn,
    subject: Option<State<Txn>>,
) -> impl Future<Output = TCResult<State<Txn>>> + Send + 'static
where
    Txn: OpExecutor,
{
    // Clone eagerly so the returned future owns its transaction before polling.
    let txn = txn.clone();
    async move {
        let subject = subject.map(Arc::new);
        resolve_scalar(
            Scalar::Ref(Box::new(reference)),
            &HashMap::new(),
            &txn,
            subject.as_ref(),
        )
        .await
    }
}

fn is_state_link(link: &Link) -> bool {
    link.host().is_none()
        && link
            .path()
            .first()
            .is_some_and(|segment| segment.as_str() == "state")
}

async fn get_link<Txn: OpExecutor>(txn: &Txn, link: Link, key: Scalar) -> TCResult<State<Txn>> {
    if is_state_link(&link) {
        let routes = ScalarRoutes::<State<Txn>>::default();
        routes.get(txn, &link.path()[1..], key).await
    } else {
        txn.get(link, key).await
    }
}

async fn post_link<Txn: OpExecutor>(
    txn: &Txn,
    link: Link,
    params: Map<State<Txn>>,
) -> TCResult<State<Txn>> {
    if is_state_link(&link) {
        let routes = ScalarRoutes::<State<Txn>>::default();
        routes.post(txn, &link.path()[1..], params).await
    } else {
        txn.post(link, params).await
    }
}

async fn delete_link<Txn: OpExecutor>(txn: &Txn, link: Link, key: Scalar) -> TCResult<State<Txn>> {
    if is_state_link(&link) {
        let routes = ScalarRoutes::<State<Txn>>::default();
        routes.delete(txn, &link.path()[1..], key).await?;
    } else {
        txn.delete(link, key).await?;
    }

    Ok(State::default())
}

fn while_params<Txn: tc_collection::StorageContext>(
    state: State<Txn>,
) -> TCResult<Map<State<Txn>>> {
    let mut params = Map::new();
    let state_id: Id = "state"
        .parse()
        .map_err(|err| TCError::internal(format!("invalid while state id: {err}")))?;

    params.insert(state_id, state);
    Ok(params)
}

fn values_to_params_for_opdef<Txn: OpExecutor>(
    values: &HashMap<Id, State<Txn>>,
    opdef: &OpDef,
) -> Map<State<Txn>> {
    let mut params = Map::new();
    let mut required = std::collections::BTreeSet::new();
    opdef.requires(&mut required);
    for id in required {
        if let Some(value) = values.get(&id) {
            params.insert(id, value.clone());
        }
    }

    params
}

fn state_to_opdef<Txn: tc_collection::StorageContext>(state: State<Txn>) -> TCResult<OpDef> {
    match state {
        State::Scalar(Scalar::Op(op)) => Ok(op),
        _ => Err(TCError::bad_request("expected a callback OpDef")),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/resolve.rs"]
mod tests;
