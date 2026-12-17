use async_hash::{Digest, Hash, Output};
use pathlink::{label, path_label, Label, PathBuf, PathLabel, PathSegment};
pub use tc_collection::CollectionType;
use tc_value::{
    class::{Class, NativeClass},
    ValueType,
};

const OBJECT_PREFIX: PathLabel = path_label(&["state", "object"]);
const LABEL_CLASS: Label = label("class");
const LABEL_INSTANCE: Label = label("instance");

/// TinyChain state classes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateType {
    Scalar(ValueType),
    Map,
    Tuple,
    Collection(CollectionType),
    Object(ObjectType),
}

/// Canonical runtime object classes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObjectType {
    Class,
    Instance,
}

impl Class for StateType {}

impl<D: Digest> Hash<D> for StateType {
    fn hash(self) -> Output<D> {
        Hash::<D>::hash(&self)
    }
}

impl<D: Digest> Hash<D> for &StateType {
    fn hash(self) -> Output<D> {
        match self {
            StateType::Scalar(class) => Hash::<D>::hash(class),
            class => Hash::<D>::hash(format_args!("{}", class.path())),
        }
    }
}

impl NativeClass for StateType {
    fn from_path(path: &[PathSegment]) -> Option<Self> {
        if path == &tc_ir::SCALAR_MAP[..] {
            return Some(Self::Map);
        }

        if path == &tc_ir::SCALAR_TUPLE[..] {
            return Some(Self::Tuple);
        }

        if let [prefix @ .., suffix] = path {
            if prefix == &OBJECT_PREFIX[..] {
                return match suffix.as_str() {
                    value if value == &*LABEL_CLASS => Some(ObjectType::Class),
                    value if value == &*LABEL_INSTANCE => Some(ObjectType::Instance),
                    _ => None,
                }
                .map(Self::Object);
            }
        }

        if let Some(collection) = CollectionType::from_path(path) {
            return Some(Self::Collection(collection));
        }

        ValueType::from_path(path).map(Self::Scalar)
    }

    fn path(&self) -> PathBuf {
        match self {
            Self::Scalar(value_type) => value_type.path(),
            Self::Map => tc_ir::SCALAR_MAP.into(),
            Self::Tuple => tc_ir::SCALAR_TUPLE.into(),
            Self::Collection(collection_type) => collection_type.path(),
            Self::Object(object_type) => PathBuf::from(OBJECT_PREFIX).append(match object_type {
                ObjectType::Class => LABEL_CLASS,
                ObjectType::Instance => LABEL_INSTANCE,
            }),
        }
    }
}

impl From<ValueType> for StateType {
    fn from(value_type: ValueType) -> Self {
        StateType::Scalar(value_type)
    }
}

impl From<CollectionType> for StateType {
    fn from(collection_type: CollectionType) -> Self {
        StateType::Collection(collection_type)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/codec/class.rs"]
mod tests;
