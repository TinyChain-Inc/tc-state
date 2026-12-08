use super::*;

#[test]
fn native_class_paths_round_trip() {
    for (path, class) in [
        (
            "/state/collection/btree",
            StateType::Collection(CollectionType::BTree(tc_collection::BTreeType)),
        ),
        ("/state/object/class", StateType::Object(ObjectType::Class)),
        (
            "/state/object/instance",
            StateType::Object(ObjectType::Instance),
        ),
    ] {
        let canonical: PathBuf = path.parse().unwrap();
        assert_eq!(class.path(), canonical);
        assert_eq!(StateType::from_path(&canonical), Some(class));
    }

    for path in [
        "/state/object",
        "/state/object/class/member",
        "/state/object/unknown",
    ] {
        let path: PathBuf = path.parse().unwrap();
        assert_eq!(StateType::from_path(&path), None);
    }
}
