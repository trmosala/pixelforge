// An author-constructed 13x1 4444 picture. Four zero DCs per color
// component. Sixteen identical alpha codes (3 padded pixels at right);
// the alpha stream ends at the visible height, as specified by RDD 36.
pub fn flat(alpha_bits: u8, value: u16) -> Vec<u8> {
    let delta = (u32::from(value) + 1) % (1 << alpha_bits);
    let mut alpha = format!("1{delta:0width$b}01111", width = usize::from(alpha_bits));
    while !alpha.len().is_multiple_of(8) {
        alpha.push('0');
    }
    let mut slice = vec![
        8 << 3,
        1,
        0,
        2,
        0,
        2,
        0,
        2,
        0x82,
        0x30,
        0x82,
        0x30,
        0x82,
        0x30,
    ];
    for bits in alpha.as_bytes().as_chunks::<8>().0 {
        slice.push(u8::from_str_radix(std::str::from_utf8(bits).unwrap(), 2).unwrap());
    }
    let mut packet = vec![0; 38];
    packet[4..8].copy_from_slice(b"icpf");
    packet[9] = 20;
    packet[11] = 1;
    packet[17] = 13;
    packet[19] = 1;
    packet[20] = 0xc0;
    packet[25] = alpha_bits / 8;
    packet[28] = 8 << 3;
    packet[32] = 10 + slice.len() as u8;
    packet[37] = slice.len() as u8;
    packet.extend(slice);
    let size = (packet.len() as u32).to_be_bytes();
    packet[..4].copy_from_slice(&size);
    packet
}
