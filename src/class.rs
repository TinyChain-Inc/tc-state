//! User-defined Class and instance semantics.
//!
use std::borrow::Borrow;
use std::collections::{BTreeMap, HashSet};
use std::fmt;

use async_hash::{Digest as AsyncDigest, Hash as AsyncHash, Output};
use destream::de::FromStream;
use destream::{de, en, EncodeMap};
use pathlink::Link;
use tc_ir::{Id, Map, Scalar, Typed};
use tc_value::class::NativeClass;
use tc_value::Value;

use super::{State, StateType};

/// A user-defined Class definition or concrete instance carried by [`State`].
#[derive(Clone, Debug)]
pub enum Object<Txn: tc_collection::StorageContext> {
    Class(ClassDef),
    Instance(ClassInstance<Txn>),
}

impl<Txn: tc_collection::StorageContext> From<ClassDef> for Object<Txn> {
    fn from(class: ClassDef) -> Self {
        Self::Class(class)
    }
}

impl<Txn: tc_collection::StorageContext> From<ClassInstance<Txn>> for Object<Txn> {
    fn from(instance: ClassInstance<Txn>) -> Self {
        Self::Instance(instance)
    }
}

/// The default maximum number of user-defined classes visited during lookup.
pub const MAX_INHERITANCE_DEPTH: usize = 64;

/// An immutable user-defined Class definition.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassDef {
    identity: Link,
    digest: [u8; 32],
    extends: Link,
    prototype: Map<Scalar>,
}

impl ClassDef {
    pub fn new(identity: Link, extends: Link, prototype: Map<Scalar>) -> Self {
        type Sha256 = async_hash::Sha256;
        let digest =
            hash_definition::<Sha256>(&extends, AsyncHash::<Sha256>::hash(Typed(&prototype)))
                .into();

        Self {
            identity,
            digest,
            extends,
            prototype,
        }
    }

    /// Construct a Class from the parent/prototype map accepted by the Class application root.
    pub fn from_definition(identity: Link, definition: Scalar) -> Result<Self, ClassError> {
        let Scalar::Map(mut definition) = definition else {
            return Err(ClassError::MalformedDefinition(
                "a Class body must be a map".to_string(),
            ));
        };

        let parent = definition
            .remove("parent")
            .ok_or_else(|| ClassError::MalformedDefinition("missing Class parent".to_string()))?;

        let prototype = definition.remove("prototype").ok_or_else(|| {
            ClassError::MalformedDefinition("missing Class prototype".to_string())
        })?;

        if !definition.is_empty() {
            return Err(ClassError::MalformedDefinition(
                "unknown Class body field".to_string(),
            ));
        }

        let parent = match parent {
            Scalar::Value(Value::Link(link)) => link,
            Scalar::Value(Value::String(parent)) => parent
                .parse()
                .map_err(|err| ClassError::InvalidParent(format!("{err}")))?,
            _ => {
                return Err(ClassError::InvalidParent(
                    "a Class parent must be a canonical URI".to_string(),
                ))
            }
        };

        let Scalar::Map(prototype) = prototype else {
            return Err(ClassError::MalformedDefinition(
                "a Class prototype must be a map".to_string(),
            ));
        };

        Ok(Self::new(identity, parent, prototype))
    }

    /// Return the parent/prototype map accepted by the Class application root.
    pub fn definition(&self) -> Scalar {
        Scalar::Map(Map::from_iter([
            (
                "parent".parse().expect("Class field"),
                Scalar::from(Value::Link(self.extends.clone())),
            ),
            (
                "prototype".parse().expect("Class field"),
                Scalar::Map(self.prototype.clone()),
            ),
        ]))
    }

    pub fn identity(&self) -> &Link {
        &self.identity
    }

    /// Return the format-neutral digest of the declared parent and typed prototype.
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    /// Return the link to the built-in or user-defined base of this class.
    pub fn extends(&self) -> &Link {
        &self.extends
    }

    pub(super) fn user_defined_superclass(&self) -> Option<&Link> {
        let extends = self.extends();
        if extends.host().is_none() && StateType::from_path(extends.path()).is_some() {
            None
        } else {
            Some(extends)
        }
    }

    pub fn prototype(&self) -> &Map<Scalar> {
        &self.prototype
    }
}

impl<D: AsyncDigest> AsyncHash<D> for &ClassDef {
    fn hash(self) -> Output<D> {
        let mut digest = D::new();
        digest.update(AsyncHash::<D>::hash(&self.identity));
        digest.update(hash_definition::<D>(
            &self.extends,
            AsyncHash::<D>::hash(&self.prototype),
        ));

        digest.finalize()
    }
}

fn hash_definition<D: AsyncDigest>(extends: &Link, prototype: Output<D>) -> Output<D> {
    let mut digest = D::new();
    digest.update(AsyncHash::<D>::hash(extends));
    digest.update(prototype);
    digest.finalize()
}

/// Validate a Class batch in one memoized inheritance traversal.
pub fn validate_classes(
    classes: &BTreeMap<Link, impl Borrow<ClassDef>>,
    roots: impl IntoIterator<Item = Link>,
) -> Result<(), ClassError> {
    type Members = BTreeMap<Id, bool>;

    let mut memo = BTreeMap::<Link, (usize, Members)>::new();
    for identity in roots {
        let mut identity = &identity;
        let mut ancestry = Ancestry::default();
        let mut frames = Vec::new();
        let (mut depth, mut members) = loop {
            if let Some((depth, members)) = memo.get(identity) {
                ancestry.check_depth(*depth)?;
                break (*depth, members.clone());
            }

            ancestry.visit(identity)?;
            let class: &ClassDef = classes
                .get(identity)
                .ok_or_else(|| ClassError::InvalidParent(identity.to_string()))?
                .borrow();

            frames.push((identity, class));
            match class.user_defined_superclass() {
                Some(superclass) => identity = superclass,
                None => break (0, Members::new()),
            }
        };

        while let Some((identity, class)) = frames.pop() {
            merge_members(class, &mut members)?;
            depth += 1;
            memo.insert(identity.clone(), (depth, members.clone()));
        }
    }

    Ok(())
}

impl de::FromStream for ClassDef {
    type Context = ();

    async fn from_stream<D: de::Decoder>((): (), decoder: &mut D) -> Result<Self, D::Error> {
        Self::decode_with_depth(decoder, tc_ir::MAX_SCALAR_DEPTH).await
    }
}

impl ClassDef {
    pub(crate) fn within_depth(&self, remaining: usize) -> bool {
        remaining
            .checked_sub(1)
            .is_some_and(|n| self.prototype().values().all(|value| value.within_depth(n)))
    }

    pub(crate) async fn decode_with_depth<D: de::Decoder>(
        decoder: &mut D,
        remaining: usize,
    ) -> Result<Self, D::Error> {
        let mut map = decoder.open_container(de::Kind::Map, None).await?;
        let mut identity = None;
        let mut digest = None;
        let mut parent = None;
        let mut prototype = None;
        while map.slot() != de::Slot::End {
            let key = String::from_stream((), decoder).await?;
            decoder.finish_child(&mut map).await?;
            match key.as_str() {
                "identity" if identity.is_none() => {
                    identity = Some(String::from_stream((), decoder).await?)
                }
                "digest" if digest.is_none() => {
                    digest = Some(String::from_stream((), decoder).await?)
                }
                "parent" if parent.is_none() => {
                    parent = Some(String::from_stream((), decoder).await?)
                }
                "prototype" if prototype.is_none() => {
                    // Keep Class decoder construction small in recursive State decoding.
                    let Scalar::Map(values) =
                        Box::pin(tc_ir::decode_scalar(decoder, remaining)).await?
                    else {
                        return Err(de::Error::custom("expected Class prototype map"));
                    };

                    prototype = Some(values);
                }
                _ => {
                    return Err(de::Error::custom(format!(
                        "unexpected or repeated Class field {key}"
                    )))
                }
            }

            decoder.finish_child(&mut map).await?;
        }

        let extends = parent
            .ok_or_else(|| de::Error::custom("missing Class parent"))?
            .parse::<Link>()
            .map_err(|error| de::Error::custom(format!("invalid Class parent: {error}")))?;

        let prototype = prototype.ok_or_else(|| de::Error::custom("missing Class prototype"))?;

        let identity = identity
            .ok_or_else(|| de::Error::custom("missing identity"))?
            .parse::<Link>()
            .map_err(de::Error::custom)?;

        let expected = decode_digest(&digest.ok_or_else(|| de::Error::custom("missing digest"))?)
            .map_err(de::Error::custom)?;

        let class = Self::new(identity, extends, prototype);
        if class.digest != expected {
            return Err(de::Error::custom(ClassError::DefinitionDigestMismatch));
        }

        Ok(class)
    }
}

impl<'en> en::IntoStream<'en> for ClassDef {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let mut map = encoder.encode_map(Some(4))?;
        map.encode_entry("identity", self.identity)?;
        map.encode_entry("digest", hex::encode(self.digest))?;
        map.encode_entry("parent", self.extends)?;
        map.encode_entry("prototype", self.prototype)?;
        map.end()
    }
}

impl<'en> en::ToStream<'en> for ClassDef {
    fn to_stream<E: en::Encoder<'en>>(&'en self, encoder: E) -> Result<E::Ok, E::Error> {
        let mut map = encoder.encode_map(Some(4))?;
        map.encode_entry("identity", &self.identity)?;
        map.encode_entry("digest", hex::encode(self.digest))?;
        map.encode_entry("parent", self.extends())?;
        map.encode_entry("prototype", self.prototype())?;
        map.end()
    }
}

fn decode_digest(value: &str) -> Result<[u8; 32], String> {
    let bytes = hex::decode(value).map_err(|err| format!("invalid Class digest: {err}"))?;
    bytes
        .try_into()
        .map_err(|_| "a Class digest must contain exactly 32 bytes".to_string())
}

/// A concrete instance of a user-defined Class.
#[derive(Clone, Debug)]
pub struct ClassInstance<Txn: tc_collection::StorageContext> {
    parent: Box<State<Txn>>,
    class: ClassDef,
    members: Map<State<Txn>>,
}

impl<Txn: tc_collection::StorageContext> ClassInstance<Txn> {
    pub fn new(parent: State<Txn>, class: ClassDef, members: Map<State<Txn>>) -> Self {
        Self {
            parent: Box::new(parent),
            class,
            members,
        }
    }

    pub fn parent(&self) -> &State<Txn> {
        &self.parent
    }

    pub fn class(&self) -> &ClassDef {
        &self.class
    }

    pub fn members(&self) -> &Map<State<Txn>> {
        &self.members
    }

    pub fn into_parts(self) -> (State<Txn>, ClassDef, Map<State<Txn>>) {
        (*self.parent, self.class, self.members)
    }
}

/// Typed Class construction and lookup failures.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ClassError {
    DefinitionDigestMismatch,
    MalformedDefinition(String),
    InvalidParent(String),
    UnsupportedOverride { member: Id },
    InheritanceCycle,
    InheritanceDepthExceeded { limit: usize },
}

impl fmt::Display for ClassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DefinitionDigestMismatch => f.write_str("Class definition digest mismatch"),
            Self::MalformedDefinition(reason) => write!(f, "malformed Class definition: {reason}"),
            Self::InvalidParent(parent) => write!(f, "invalid Class parent: {parent}"),
            Self::UnsupportedOverride { member } => {
                write!(f, "unsupported override of Class member {member}")
            }
            Self::InheritanceCycle => f.write_str("Class inheritance cycle"),
            Self::InheritanceDepthExceeded { limit } => {
                write!(f, "Class inheritance exceeds depth limit {limit}")
            }
        }
    }
}

impl std::error::Error for ClassError {}

impl ClassDef {
    /// Validate a new definition against the installed Classes in this transaction.
    pub async fn validate_install<Txn: super::Gateway>(&self, txn: &Txn) -> tc_error::TCResult<()> {
        let mut ancestry = Ancestry::default();
        let mut members = BTreeMap::new();
        let mut class = self;
        let mut installed;
        loop {
            ancestry
                .visit(class.identity())
                .map_err(tc_error::TCError::bad_request)?;

            merge_members(class, &mut members).map_err(tc_error::TCError::bad_request)?;
            let Some(superclass) = class.user_defined_superclass() else {
                return Ok(());
            };

            ancestry
                .check_next(superclass)
                .map_err(tc_error::TCError::bad_request)?;

            installed = txn.resolve_class(superclass).await?.0;
            class = &installed;
        }
    }
}

#[derive(Default)]
pub(super) struct Ancestry {
    visited: HashSet<Link>,
}

impl Ancestry {
    pub(super) fn check_next(&self, identity: &Link) -> Result<(), ClassError> {
        self.check_depth(1)?;
        if self.visited.contains(identity) {
            return Err(ClassError::InheritanceCycle);
        }

        Ok(())
    }

    pub(super) fn visit(&mut self, identity: &Link) -> Result<(), ClassError> {
        self.check_next(identity)?;
        self.visited.insert(identity.clone());
        Ok(())
    }

    fn check_depth(&self, remaining: usize) -> Result<(), ClassError> {
        if self.visited.len() + remaining > MAX_INHERITANCE_DEPTH {
            return Err(ClassError::InheritanceDepthExceeded {
                limit: MAX_INHERITANCE_DEPTH,
            });
        }

        Ok(())
    }
}

fn merge_members(class: &ClassDef, members: &mut BTreeMap<Id, bool>) -> Result<(), ClassError> {
    for (member, value) in class.prototype() {
        let method = matches!(value, Scalar::Op(_));
        if members
            .insert(member.clone(), method)
            .is_some_and(|other| other != method)
        {
            return Err(ClassError::UnsupportedOverride {
                member: member.clone(),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/class.rs"]
mod tests;
