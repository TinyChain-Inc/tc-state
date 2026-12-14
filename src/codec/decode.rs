use std::{fmt, future::Future, marker::PhantomData};

use destream::de::{self, Error as _, FromStream};
use futures::future::BoxFuture;
use pathlink::PathBuf;
use tc_collection::StorageContext;
use tc_ir::{Id, Map, Scalar};
use tc_value::{class::NativeClass, Value};

use crate::{
    ClassDef, ClassInstance, Object, State,
    codec::class::{ObjectType, StateType},
};

fn descend<E: de::Error>(remaining: usize) -> Result<usize, E> {
    remaining.checked_sub(1).ok_or_else(|| {
        E::custom(format!(
            "State structural nesting exceeds {}",
            tc_ir::MAX_SCALAR_DEPTH
        ))
    })
}

impl<Txn: StorageContext> de::FromStream for State<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(context: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        decode_state(context, decoder, tc_ir::MAX_SCALAR_DEPTH).await
    }
}

/// Decode State using its caller's remaining structural allowance and delegated
/// collection allocation context.
pub fn decode_state<Txn: StorageContext, D: de::Decoder>(
    context: Txn,
    decoder: &mut D,
    remaining: usize,
) -> BoxFuture<'_, Result<State<Txn>, D::Error>> {
    // Keep the decoder's recursive future out of its consumers' frames.
    Box::pin(read_state(
        &Native::<Txn>(PhantomData),
        context,
        decoder,
        remaining.min(tc_ir::MAX_SCALAR_DEPTH),
    ))
}

/// The destination of a format-neutral State traversal. Container outputs are
/// built incrementally. The collection destination owns its enclosing tag so
/// it can finish immediately or retain a cursor for a streaming consumer.
pub trait StateDecoder<D: de::Decoder>: Sync {
    type Context: Send;
    type Output: Send;
    type Mapping: Send;
    type Sequence: Send;
    type Error: Send;

    fn error(error: D::Error) -> Self::Error;

    fn child(&self, context: &Self::Context, name: impl fmt::Display) -> Self::Context;

    fn admit(&self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn scalar(&self, context: Self::Context, value: Scalar) -> Result<Self::Output, Self::Error>;

    fn class(&self, class: ClassDef) -> Result<Self::Output, Self::Error>;

    fn sequence(&self) -> Result<Self::Sequence, Self::Error>;

    fn push(&self, sequence: &mut Self::Sequence, value: Self::Output) -> Result<(), Self::Error>;

    fn tuple(&self, sequence: Self::Sequence) -> Self::Output;

    fn mapping(&self) -> Result<Self::Mapping, Self::Error>;

    fn contains(&self, map: &Self::Mapping, key: &Id) -> Result<bool, Self::Error>;

    fn insert(
        &self,
        map: &mut Self::Mapping,
        key: Id,
        value: Self::Output,
    ) -> Result<(), Self::Error>;

    fn map(&self, map: Self::Mapping) -> Self::Output;

    fn collection(
        &self,
        context: Self::Context,
        decoder: &mut D,
        class: tc_collection::CollectionType,
        tag: de::Container,
    ) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send;

    fn instance<'a>(
        &'a self,
        context: Self::Context,
        decoder: &'a mut D,
        remaining: usize,
    ) -> BoxFuture<'a, Result<Self::Output, Self::Error>>;
}

/// Read one State directly into the caller's destination.
pub async fn read_state<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    context: V::Context,
    decoder: &mut D,
    remaining: usize,
) -> Result<V::Output, V::Error> {
    visitor.admit()?;
    match decoder.peek_kind().await.map_err(V::error)? {
        de::Kind::Leaf => {
            let value = Box::pin(Value::from_stream((), decoder))
                .await
                .map_err(V::error)?;

            visitor.scalar(context, Scalar::from(value))
        }
        de::Kind::Seq => tuple(visitor, context, decoder, remaining).await,
        de::Kind::Map => {
            let mut cursor = decoder
                .open_container(de::Kind::Map, None)
                .await
                .map_err(V::error)?;

            if cursor.slot() == de::Slot::End {
                descend::<D::Error>(remaining).map_err(V::error)?;
                return visitor.mapping().map(|map| visitor.map(map));
            }

            let key = String::from_stream((), decoder).await.map_err(V::error)?;
            decoder.finish_child(&mut cursor).await.map_err(V::error)?;
            match key.parse::<Id>() {
                Ok(id) => Box::pin(map(visitor, context, decoder, cursor, id, remaining))
                    .await
                    .map(|map| visitor.map(map)),
                Err(_) => Box::pin(tagged(visitor, context, decoder, cursor, key, remaining)).await,
            }
        }
    }
}

async fn tuple<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    context: V::Context,
    decoder: &mut D,
    remaining: usize,
) -> Result<V::Output, V::Error> {
    let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
    let mut cursor = decoder
        .open_container(de::Kind::Seq, None)
        .await
        .map_err(V::error)?;

    let mut values = visitor.sequence()?;
    let mut index = 0usize;

    while cursor.slot() != de::Slot::End {
        let child = visitor.child(&context, index);
        let value = Box::pin(read_state(visitor, child, decoder, remaining)).await?;
        decoder.finish_child(&mut cursor).await.map_err(V::error)?;
        visitor.push(&mut values, value)?;
        index += 1;
    }

    Ok(visitor.tuple(values))
}

async fn map<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    context: V::Context,
    decoder: &mut D,
    mut cursor: de::Container,
    mut id: Id,
    remaining: usize,
) -> Result<V::Mapping, V::Error> {
    let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
    let mut values = visitor.mapping()?;

    loop {
        if visitor.contains(&values, &id)? {
            return Err(V::error(D::Error::custom("duplicate state map member")));
        }

        let child = visitor.child(&context, id.as_str());
        let value = Box::pin(read_state(visitor, child, decoder, remaining)).await?;
        decoder.finish_child(&mut cursor).await.map_err(V::error)?;
        visitor.insert(&mut values, id, value)?;
        if cursor.slot() == de::Slot::End {
            return Ok(values);
        }

        let key = String::from_stream((), decoder).await.map_err(V::error)?;
        decoder.finish_child(&mut cursor).await.map_err(V::error)?;
        id = key
            .parse()
            .map_err(|error| V::error(D::Error::custom(error)))?;
    }
}

async fn tagged<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    context: V::Context,
    decoder: &mut D,
    mut cursor: de::Container,
    key: String,
    remaining: usize,
) -> Result<V::Output, V::Error> {
    let path = key.parse::<PathBuf>().ok();
    let class = path.as_deref().and_then(StateType::from_path);

    let state = match class {
        Some(StateType::Tuple) => {
            if decoder.peek_kind().await.map_err(V::error)? != de::Kind::Seq {
                return Err(V::error(D::Error::custom(
                    "expected a TinyChain state tuple",
                )));
            }

            Box::pin(tuple(visitor, context, decoder, remaining)).await?
        }
        Some(StateType::Collection(class)) => {
            return Box::pin(visitor.collection(context, decoder, class, cursor)).await;
        }
        Some(StateType::Scalar(_)) | None => {
            return Box::pin(tc_ir::decode_scalar_entry(
                decoder, cursor, key, path, remaining,
            ))
            .await
            .map_err(V::error)
            .and_then(|value| visitor.scalar(context, value));
        }
        Some(StateType::Object(ObjectType::Class)) => {
            let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
            let class = Box::pin(ClassDef::decode_with_depth(decoder, remaining))
                .await
                .map_err(V::error)?;

            visitor.class(class)?
        }
        Some(StateType::Object(ObjectType::Instance)) => {
            let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
            visitor.instance(context, decoder, remaining).await?
        }
    };

    Box::pin(finish_state_tag(decoder, &mut cursor))
        .await
        .map_err(V::error)?;

    Ok(state)
}

struct Native<Txn>(PhantomData<fn() -> Txn>);

impl<Txn: StorageContext, D: de::Decoder> StateDecoder<D> for Native<Txn> {
    type Context = Txn;
    type Output = State<Txn>;
    type Mapping = Map<State<Txn>>;
    type Sequence = Vec<State<Txn>>;
    type Error = D::Error;

    fn error(error: D::Error) -> Self::Error {
        error
    }

    fn child(&self, context: &Txn, name: impl fmt::Display) -> Txn {
        context.subcontext(name.to_string())
    }

    fn scalar(&self, _context: Txn, value: Scalar) -> Result<Self::Output, Self::Error> {
        Ok(State::from(value))
    }

    fn class(&self, class: ClassDef) -> Result<Self::Output, Self::Error> {
        Ok(State::from(Object::Class(class)))
    }

    fn sequence(&self) -> Result<Self::Sequence, Self::Error> {
        Ok(Vec::new())
    }

    fn push(&self, sequence: &mut Self::Sequence, value: Self::Output) -> Result<(), Self::Error> {
        sequence.try_reserve(1).map_err(D::Error::custom)?;
        sequence.push(value);
        Ok(())
    }

    fn tuple(&self, sequence: Self::Sequence) -> Self::Output {
        State::Tuple(sequence)
    }

    fn mapping(&self) -> Result<Self::Mapping, Self::Error> {
        Ok(Map::new())
    }

    fn contains(&self, map: &Self::Mapping, key: &Id) -> Result<bool, Self::Error> {
        Ok(map.contains_key(key))
    }

    fn insert(
        &self,
        map: &mut Self::Mapping,
        key: Id,
        value: Self::Output,
    ) -> Result<(), Self::Error> {
        map.insert(key, value);
        Ok(())
    }

    fn map(&self, map: Self::Mapping) -> Self::Output {
        State::Map(map)
    }

    async fn collection(
        &self,
        context: Txn,
        decoder: &mut D,
        class: tc_collection::CollectionType,
        mut tag: de::Container,
    ) -> Result<Self::Output, Self::Error> {
        let collection =
            Box::pin(tc_collection::decode_collection(class, context, decoder)).await?;

        finish_state_tag(decoder, &mut tag).await?;
        Ok(State::Collection(collection))
    }

    fn instance<'a>(
        &'a self,
        context: Txn,
        decoder: &'a mut D,
        remaining: usize,
    ) -> BoxFuture<'a, Result<Self::Output, Self::Error>> {
        Box::pin(instance(context, decoder, remaining))
    }
}

// Keep the delimiter future out of every enclosing instance's polling frame.
// Both this helper and its child decoder are boxed at recursive boundaries.
async fn state_field<Txn: StorageContext, D: de::Decoder>(
    context: Txn,
    decoder: &mut D,
    sequence: &mut de::Container,
    remaining: usize,
) -> Result<State<Txn>, D::Error> {
    require_field::<D::Error>(sequence, 0)?;
    let value = decode_state(context, decoder, remaining).await?;
    decoder.finish_child(sequence).await?;
    Ok(value)
}

fn require_field<E: de::Error>(sequence: &de::Container, index: usize) -> Result<(), E> {
    if sequence.slot() == de::Slot::End {
        Err(E::invalid_length(index, 3))
    } else {
        Ok(())
    }
}

async fn class_field<D: de::Decoder>(
    decoder: &mut D,
    sequence: &mut de::Container,
    remaining: usize,
) -> Result<ClassDef, D::Error> {
    require_field::<D::Error>(sequence, 1)?;
    let class = Box::pin(ClassDef::decode_with_depth(decoder, remaining)).await?;
    decoder.finish_child(sequence).await?;
    Ok(class)
}

async fn members_field<Txn: StorageContext, D: de::Decoder>(
    context: Txn,
    decoder: &mut D,
    sequence: &mut de::Container,
    remaining: usize,
) -> Result<Map<State<Txn>>, D::Error> {
    require_field::<D::Error>(sequence, 2)?;
    if decoder.peek_kind().await? != de::Kind::Map {
        return Err(de::Error::custom("expected a TinyChain state map"));
    }

    let mut cursor = decoder.open_container(de::Kind::Map, None).await?;
    let members = if cursor.slot() == de::Slot::End {
        descend::<D::Error>(remaining)?;
        Map::new()
    } else {
        let key = String::from_stream((), decoder).await?;
        decoder.finish_child(&mut cursor).await?;
        Box::pin(map(
            &Native::<Txn>(PhantomData),
            context,
            decoder,
            cursor,
            key.parse().map_err(de::Error::custom)?,
            remaining,
        ))
        .await?
    };

    decoder.finish_child(sequence).await?;
    if sequence.slot() != de::Slot::End {
        return Err(de::Error::invalid_length(4, 3));
    }

    Ok(members)
}

async fn instance<Txn: StorageContext, D: de::Decoder>(
    context: Txn,
    decoder: &mut D,
    remaining: usize,
) -> Result<State<Txn>, D::Error> {
    let mut cursor = decoder.open_container(de::Kind::Seq, Some(3)).await?;
    let parent = Box::pin(state_field(
        context.subcontext("parent"),
        decoder,
        &mut cursor,
        remaining,
    ))
    .await?;

    let class = Box::pin(class_field(decoder, &mut cursor, remaining)).await?;
    let members = Box::pin(members_field(
        context.subcontext("members"),
        decoder,
        &mut cursor,
        remaining,
    ))
    .await?;

    Ok(State::from(Object::Instance(ClassInstance::new(
        parent, class, members,
    ))))
}

/// Finish a tagged State after its payload has been consumed.
pub async fn finish_state_tag<D: de::Decoder>(
    decoder: &mut D,
    map: &mut de::Container,
) -> Result<(), D::Error> {
    decoder.finish_child(map).await?;
    if map.slot() != de::Slot::End {
        return Err(de::Error::custom("unexpected extra State type map entry"));
    }

    Ok(())
}
