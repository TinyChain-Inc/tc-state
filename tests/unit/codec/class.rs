use pathlink::{label, path_label, PathBuf, PathLabel};
use tc_value::class::NativeClass;

use super::{CollectionType, ObjectType, StateType, OBJECT_PREFIX};

#[test]
fn native_class_paths_round_trip() {
    const BTREE: PathLabel = path_label(&["state", "collection", "btree"]);
    const CLASS: PathLabel = path_label(&["state", "object", "class"]);
    const INSTANCE: PathLabel = path_label(&["state", "object", "instance"]);

    for (path, class) in [
        (
            BTREE,
            StateType::Collection(CollectionType::BTree(tc_collection::BTreeType)),
        ),
        (CLASS, StateType::Object(ObjectType::Class)),
        (INSTANCE, StateType::Object(ObjectType::Instance)),
    ] {
        let canonical = PathBuf::from(path);
        assert_eq!(class.path(), canonical);
        assert_eq!(StateType::from_path(&canonical), Some(class));
    }

    for path in [
        PathBuf::from(OBJECT_PREFIX),
        StateType::Object(ObjectType::Class)
            .path()
            .append(label("member")),
        PathBuf::from(OBJECT_PREFIX).append(label("unknown")),
    ] {
        assert_eq!(StateType::from_path(&path), None);
    }
}
