use super::*;

/// A host list put in another's place, as a title list's place takes another when the list is cut at a wait, its
/// parts are detached or it is submitted (`crate::list`), with as many resets, keeps the buffer its dynamic slot
/// shows: what this thread had the one before keep is not taken for its own ([`KeptSeen`]). Taken for it, nothing
/// held the buffer once the one before was let go, while the list whose slot showed it could still run.
#[test]
fn a_host_list_in_anothers_place_keeps_what_its_slots_show() {
    let Some(host) = host() else {
        return; // no host GPU here
    };
    if !keep_by_list() {
        return; // each slot keeps its own (`LEONIDA_KEEP_BY_LIST=0`)
    }
    let heap = HostHeap::new(false, 4).expect("a host view heap");
    let index = heap.dynamic(2).expect("two dynamic slots");
    let (buffer, _) = host.shared_buffer(4096).expect("a buffer");
    let alone = crate::host::references(&buffer);
    let mut place = Some(host.new_list().expect("a host list"));
    {
        let _keeping = keeping(place.as_ref().expect("the first list"));
        heap.raw_at(index, &buffer, 0, 256);
    }
    assert_eq!(crate::host::references(&buffer), alone + 1, "the first list keeps the buffer");
    let before = place.replace(host.new_list().expect("another host list")).expect("the first list");
    let list = place.as_ref().expect("the list in its place");
    assert_eq!(list.resets(), before.resets(), "as many resets");
    {
        let _keeping = keeping(list);
        heap.raw_at(index + 1, &buffer, 0, 256);
    }
    drop(before);
    assert_eq!(crate::host::references(&buffer), alone + 1, "the list in its place keeps the buffer its slot shows");
}
