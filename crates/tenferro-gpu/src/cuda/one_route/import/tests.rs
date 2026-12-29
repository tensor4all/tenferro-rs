use super::*;

#[test]
fn the_alignment_of_an_address_is_a_power_of_two_up_to_the_common_one() {
    let expected = [
        (0, 256),
        (0x1000, 256),
        (0x1010, 16),
        (0x1008, 8),
        (0x1003, 1),
    ];
    for (address, alignment) in expected {
        assert_eq!(alignment_of(address), alignment, "{address:#x}");
    }
}
