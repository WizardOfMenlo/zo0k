use zo0k::arch::{Isa, kernels};
use zo0k::hash::{Digest, Domain};
use zo0k::{Blake3, Field, Gf2_128, Hasher, Keccak256, Rng, blake3, keccak};

const KEY: [u8; 32] = *b"whats the Elvish word for friend";

const KECCAK_256_EMPTY: &str = "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470";

const BLAKE3_EMPTY: &str = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262";

const KECCAK_F1600_ZERO_ONCE: [u64; 25] = [
    0xF1258F7940E1DDE7,
    0x84D5CCF933C0478A,
    0xD598261EA65AA9EE,
    0xBD1547306F80494D,
    0x8B284E056253D057,
    0xFF97A42D7F8E6FD4,
    0x90FEE5A0A44647C4,
    0x8C5BDA0CD6192E76,
    0xAD30A6F71B19059C,
    0x30935AB7D08FFC64,
    0xEB5AA93F2317D635,
    0xA9A6E6260D712103,
    0x81A57C16DBCF555F,
    0x43B831CD0347C826,
    0x01F22F1A11A5569F,
    0x05E5635A21D9AE61,
    0x64BEFEF28CC970F2,
    0x613670957BC46611,
    0xB87C5A554FD00ECB,
    0x8C3EE88A1CCF32C8,
    0x940C7922AE3A2614,
    0x1841F924A2C509E4,
    0x16F53526E70465C2,
    0x75F644E97F30A13B,
    0xEAF1FF7B5CECA249,
];

const KECCAK_F1600_ZERO_TWICE: [u64; 25] = [
    0x2D5C954DF96ECB3C,
    0x6A332CD07057B56D,
    0x093D8D1270D76B6C,
    0x8A20D9B25569D094,
    0x4F9C4F99E5E7F156,
    0xF957B9A2DA65FB38,
    0x85773DAE1275AF0D,
    0xFAF4F247C3D810F7,
    0x1F1B9EE6F79A8759,
    0xE4FECC0FEE98B425,
    0x68CE61B6B9CE68A1,
    0xDEEA66C4BA8F974F,
    0x33C43D836EAFB1F5,
    0xE00654042719DBD9,
    0x7CF8A9F009831265,
    0xFD5449A6BF174743,
    0x97DDAD33D8994B40,
    0x48EAD5FC5D0BE774,
    0xE3B8C8EE55B7B03C,
    0x91A0226E649E42E9,
    0x900E3129E7BADD7B,
    0x202A9EC5FAA3CCE8,
    0x5B3402464E1C3DB6,
    0x609F4E62A44C1059,
    0x20D06CD26A8FBF5C,
];

const DOMAINS: [Domain; 5] =
    [Domain::MerkleLeaf, Domain::MerkleNode, Domain::Transcript, Domain::Challenge, Domain::ProofOfWork];

const SPLITS: [usize; 11] = [0, 1, 7, 63, 64, 65, 135, 136, 1023, 1024, 1025];

const PIECE_LENS: [usize; 4] = [1, 7, 64, 1000];

const XOF_READ_LENS: [usize; 11] = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 89];

const BATCH_LANES_MAX: usize = 37;

const TIER_UPDATE_LENS: [usize; 2] = [1024, 9216];

const POW_WINDOW: u64 = 64;

const POW_BLAKE3_BITS_MIN: u32 = 33;

const POW_KECCAK256_BITS_MIN: u32 = 28;

pub const POW_LADDER_BITS_MIN: u32 = 13;

const POW_LADDER_BITS_MAX: u32 = 32;

const POW_LADDER_ROWS: usize = 20;

const BLAKE3_CHUNK_COUNTER_FIRST: u64 = (1 << 32) - 8;

const BLAKE3_CHUNK_VALUES: [&str; 16] = [
    "df17bec25547ed8bfec20385210a9b140adef6ad29421bd5a66298512925a8a1",
    "bbb0588c88a938c68a2bc286e1f82e69ebbe3000558a9252ddb23eac297fef8e",
    "49919b83610b7f889667d3f71cd08a62be2287ff6c36982c9b314fe4dc9756d5",
    "4195b4d23f31a9f7f430b024787b2b6ad883e868af1d573f392d3bae1c0224e6",
    "9fa1f4069b9d46b5e6520f1f44f0dcab805557cb447bba0a1ec0598dd2abe6c8",
    "50c485ad4657455728477412c4877a5fdc339831dd9e7bce049b5f8d83616452",
    "c8c1195b25ea06eb19a60a3581ad2c3cb3b99829a921a610d28503c0273d3104",
    "28d8cd9306e9140e4d4007fe7782e8a4cbd7d49f464847bd07fd890d9f06c04e",
    "581d37c06bfe26b3959cf0ddb26459cc9ee44ad901caed684086048d86fa326d",
    "751102fa982c93e15480f655c58f22b094ba26fabd43d9fb54f53e07699a3d02",
    "6c46742ba6c6e9676fb0bdf900e0cda57b96c09d824207a86de6f9b90b25e0fb",
    "405622a1ebda5c9d12a3941e0988d39513b5b74dda3778906a25befba349cea6",
    "9fee18b7905694ed6bac42edfa8d7db588b2d4be439e6ccaf8da4307b2fe3647",
    "fd70d1319672953ba68dfd2bed486d1c3e1d11a1cea87eb153f967967eec9f70",
    "14ca509b5bcd9f4b050942016dfd5e160f25c092e4e5378fa59702a64fa379da",
    "d756b95beacd2c358d49a2a396b2f4d7ede5257d6a32d680774ab7eb9a33908b",
];

const KECCAK_256: [(usize, &str); 13] = [
    (0, "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"),
    (1, "bc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a"),
    (63, "eed42da65350e8490c201e15dd3bdb8aeaab8618692db71db386a19b6578c59d"),
    (64, "002030bde3d4cf89919649775cd71875c4d0ab1708a380e03fefc3a28aa24831"),
    (65, "64578d7b8ae53c452c57b27375f3827854a7ead6448dc566d77a6673701f50d3"),
    (135, "cbdfd9dee5faad3818d6b06f95a219fd290b0e1706f6a82e5a595b9ce9faca62"),
    (136, "7ce759f1ab7f9ce437719970c26b0a66ff11fe3e38e17df89cf5d29c7d7f807e"),
    (137, "ac73d4fae68b8453f764007c1a20ce95994187861f0c3227a3a8e99a73a3b1db"),
    (271, "27eceb59ebc3dc8a04a5b135be641591a7278540e4556a2ba9f408194e666ec3"),
    (272, "8e2476e65823b24d96ebe239f2c1534cdf763e689e2410c3b1cb0c74e6177bfc"),
    (273, "3f02f134370e4debb95140ef49ddd3aed8c65ff1ed83a43f1b269421f179c5f9"),
    (1024, "8067fe24dad927632e32dcaf9b7958a5f301cfc4e37f419a08e059290be23370"),
    (4097, "59d5015ba6ac9c99a37af8425c89d4236df348aee58f4e9e9ddd6e75330e8611"),
];

const BLAKE3_KEYED: [(usize, &str); 15] = [
    (0, "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"),
    (1, "6d7878dfff2f485635d39013278ae14f1454b8c0a3a2d34bc1ab38228a80c95b"),
    (63, "bb1eb5d4afa793c1ebdd9fb08def6c36d10096986ae0cfe148cd101170ce37ae"),
    (64, "ba8ced36f327700d213f120b1a207a3b8c04330528586f414d09f2f7d9ccb7e6"),
    (65, "c0a4edefa2d2accb9277c371ac12fcdbb52988a86edc54f0716e1591b4326e72"),
    (1023, "c951ecdf03288d0fcc96ee3413563d8a6d3589547f2c2fb36d9786470f1b9d6e"),
    (1024, "75c46f6f3d9eb4f55ecaaee480db732e6c2105546f1e675003687c31719c7ba4"),
    (1025, "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69"),
    (2048, "879cf1fa2ea0e79126cb1063617a05b6ad9d0b696d0d757cf053439f60a99dd1"),
    (2049, "9f29700902f7c86e514ddc4df1e3049f258b2472b6dd5267f61bf13983b78dd5"),
    (4096, "befc660aea2f1718884cd8deb9902811d332f4fc4a38cf7c7300d597a081bfc0"),
    (8193, "954a2a75420c8d6547e3ba5b98d963e6fa6491addc8c023189cc519821b4a1f5"),
    (16384, "9e9fc4eb7cf081ea7c47d1807790ed211bfec56aa25bb7037784c13c4b707b0d"),
    (31744, "efa53b389ab67c593dba624d898d0f7353ab99e4ac9d42302ee64cbf9939a419"),
    (102400, "1c35d1a5811083fd7119f5d5d1ba027b4d01c0c6c49fb6ff2cf75393ea5db4a7"),
];

const BLAKE3_PLAIN: [(usize, &str); 7] = [
    (0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
    (1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"),
    (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
    (3073, "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3"),
    (16384, "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4"),
    (31744, "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47"),
    (102400, "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"),
];

const XOF_PREFIX: &str = "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69362396b77fdc0d2634a552970843722066c3c15902ae5097e00ff53f1e116f1cd5352720113a837ab2452cafbde4d54085d9cf5d21ca613071551b25d52e69d6c81123872b6f19cd3bc1333edf0c52b94de23ba772cf82636cff4542540a7738d5b93052f650937d4ccc06fde34cd9b002cdb2b4ca347bf78646951682db460f75e8642508ab9add0c1f624567f7528aefd001e49d8c625b754409726de6f7e486880f6a09518e416245ef53dfd1a1260d898b25434990dbd83ff3b02da432ea4a55af778167eec37aad66d6b5f8144439fddd508da09b7897b19b8c23e9647634c85fc393d43ff845f8e49f62b0a972fe182600783d4b794faa8139dd21ab92c450bfd3ca7ceacea13f3206689b0fff2bbfcb9c3dbec717f10387c1cefdeecb";

const XOF_AT_4064: &str = "ad842d5142a3980dde0444c2c4105aa0cfd67c3ce9ca513622fb59f482e4a1ce3b884499f00d526a3494b6369a1a107b4cbcd23b0e31887a25bdf682ef05a07e3822f18452b52fe71e2c9375de0cb45ce0dbc5f915523408fa60d671896f2e59";

const RNG_STREAM: [(u8, &str); 3] = [
    (
        0,
        "a7f91ced0533c12cd59706f2dc38c2a8c39c007ae89ab6492698778c8684c48391dd91c9a9e458303b11be9646da40b527edd5dc328cf33fd205e6db357b554c0a9d6b9fbc3ff2fd60bc102049b39e54",
    ),
    (
        1,
        "5dc76cbd474e91b7e85a02bcba29892273ebf93f20bab06b2f352313a5050c0513ff1945cf4ba3136debbcccba7c460bffa2cf57d156f88ccfe1a491732b76cc18b445509e3d5aef131bff389b0dee27",
    ),
    (
        165,
        "346e01e5d27af19d0bc7972b5e2a3bd7cc1b7800e2124ae7413c12698ede9b4134d30aec6e2c689ccafeb33ab52179ed581b3a69e7b89fb40a2a35c8946eb3d32578251463130df52641c01a0009413a",
    ),
];

const RNG_BELOW: [(u64, u64); 10] = [
    (1, 0),
    (2, 1),
    (3, 1),
    (10, 0),
    (100, 99),
    (1000, 959),
    (65537, 41110),
    (1099511627776, 491845137487),
    (9223372036854775807, 4562072368790670549),
    (6, 1),
];

const HASHER_BLAKE3: [(usize, usize, &str); 26] = [
    (0, 0, "b61d3085c7ea5894c541523cae9d0b1c01034f1666d3df7eefb3a3612b9880fe"),
    (0, 3, "f41c2e5225b708ad16c11db3725e7a8f024680c63a28df6f4579395d16d15070"),
    (0, 2000, "952dd426b8ba85780dab24b57ec78a72c974f92bfe82f573449d047059d07e45"),
    (1, 0, "beec4c5e6191815845447a82c86d05adfd74c7b02fa12a82f30cddd44469edac"),
    (1, 3, "c4c55e2661e28b3b2a8937df441a2b040d4c6ad116e49c15cb53ce8a46a44dbb"),
    (1, 2000, "b36c64bfbef9372ff62ea1a6544a62a83f337d27c2d451f1668540cb1b9f1dd7"),
    (2, 0, "ed842d1c2a81dfa10aec7e9063d289e4ae64c13f3f8e040f48184f164c010e6a"),
    (2, 3, "52b0dc5c41674936ba733fc765cca1ae8cfa986fb9c853c5e98fbda942661366"),
    (2, 2000, "79d2821aa7dae024247664fed95f8d597048c62ab69fa481d531f7f74e9adb32"),
    (3, 0, "0337a545210ee3302bc7a8576c5683ee8e2e263baa11a0533d8c485d455fd541"),
    (3, 3, "4fcf1f8785f3f7cb7855219cc0d98ee60ed84994365f474312ab61df6bc9fa4b"),
    (3, 2000, "57b54db3fa4d3e473f3af50e95dbc106c225cc0abc580b6799dfced3b0709e15"),
    (4, 0, "345fa593424b1fb5c362f4e3d5ac291bbaf054a28d4d37d062cd496dc9a4f317"),
    (4, 3, "7ecceb87113a2b7f31148b2d8fb3af3b39b5a0ff708bd2657f3e00174dc78373"),
    (4, 2000, "361405f8635a6cb13af6d5a2dea1c84c39b21f1e27180d5021c92d994eab05b5"),
    (0, 1025, "3babe70daec3c6a54f5e9c022fe3c232e3fe665943e6cf0581af04a52c7d367a"),
    (0, 3073, "c61e0174f2f22b843d8922e1c7bce42adb99f1963eb65394d19daf3c5b5fb8bb"),
    (0, 5121, "9c45163b3eff737ac4a2107b5d631b58ba13fac34c39e838feb3d9e4cfae81e9"),
    (2, 1025, "05011fabb77c8b9ef11393b8bed5e46a28385c23fdba55647c0a8b50dfbae939"),
    (2, 3073, "9c3a65e052333f6929c58476ae2fda4c109999a7e0dcdf746a7e849645fd0360"),
    (2, 5121, "eadc81afef03529a7af81b92fe86c63e6327d22094023a1064e086f8063b2178"),
    (0, 2049, "eec0b1a1e47260858a35741ff5f3b3e0203b40a72635da5013fb33a785e1044a"),
    (0, 4097, "b280902059a58769c4c4a0fb15ee1af4a666eabce687055c2523f1fefc9d3942"),
    (0, 6145, "589e9a0746ea648baeefe5e7310686d77f6886f140e8f209ddd3bb95dfe13e72"),
    (0, 7169, "c679ac59f8d876f335b5f0962ca1f062a11271e946b43f45a2cc250186e46a1e"),
    (0, 8192, "17462dd32309efdd3da7b44a4dccd9deff98c01e7bbce42e467b5b1014279b7d"),
];

const HASHER_KECCAK256: [(usize, usize, &str); 27] = [
    (0, 0, "88fd017a5b4b1ee9731ef94afb6d2d3cda2d6cdd294b007749ffe36f907e159d"),
    (0, 3, "88f154cb8fe21b74b653988c26ab506ae502fddf82017df26eac54a290b3a24b"),
    (0, 2000, "0cd4341cf54002a83a851500dde569ae260da994820c9c94f322e6d124a1892e"),
    (1, 0, "5e1ad9b19bd0d202dc605e5019c731be9463a537f108101d9eb3522f53c0294a"),
    (1, 3, "6ec30c307b2ba1bb76ffdab3928244a5519c2086432a810c1217212854e22adf"),
    (1, 2000, "e0382d2df192383adbc8ec886793e7f4c781747417453e01e6cd353ab166fd43"),
    (2, 0, "62ca87aaaf2129f8254a2390c71c4d611e10451d11aa8c847d84441598f1b9dd"),
    (2, 3, "ba908f1511f21bcc58f13c6496bffc53f91b1d36b706244a29c727cbe4d49bc5"),
    (2, 2000, "29e7b3af9c46575b7a37c7f5b6da71fc7a02f17f538aa91a889ff49233e7b453"),
    (3, 0, "c730c1cfdcfc1996dbf8a163463136bb5143023e6ccd614c7ee6a59a17ff5784"),
    (3, 3, "6f0532d08f400270dcfa58703648fe00bda7a2b638a48e7d41db49288dea865e"),
    (3, 2000, "b12bb5147b746130e513d75d5b87a65db99a07035606cef7d3904fb217efe3f5"),
    (4, 0, "a75bc89cf2b8f2a04ab0a1c9da6e0f65e1d9231a202aca8b269b7088b0232332"),
    (4, 3, "b7b62f095ca11aa45d82e73602da20419a4f6491470619f3b803b7f37ca7dc93"),
    (4, 2000, "b546419f480b984f5043f71de5b934ef5bd43218ee04c3ac177ee8054711e3ac"),
    (0, 103, "874f0d550724bc2572ab1d39703383c7524c2d59c501d3e7674cab2f9428fc2e"),
    (0, 104, "8116cbf3185043aab5d1fc213d089a74cf230753499bd64046bbd866af9f6480"),
    (2, 103, "a4e30cb4954c7fc2f8f1a483cd5ee110ee7199f893ca8c14a76ff5612cbba327"),
    (2, 104, "8479fac396d81f22bf979b1fe90766db9d53c984cce91a48f7e78acd31b04afc"),
    (0, 239, "b01bf6969729a3a6e91fe080e962d7677cfcf50319411ace86c4f2ca7694a2af"),
    (0, 240, "6e817e46f67147c869f8678cb74bf4296519d73d47eef8a52b4dad54830ecb9a"),
    (0, 375, "116e4b149a05d46292e0794404ecc76f08b72112461e6d3227f91d94d74c9982"),
    (0, 376, "2e0c84d49668bf7c030099bac71c90fd7b12cde174973f5496023d6d456f27e4"),
    (2, 239, "e51b42ae2c1c1e5a017380af6ec312b4be6b7254e62c76c2aef6e6335dabfe78"),
    (2, 240, "20d717830503060b849991c58b5804fa25415a653ca7be46721165af047b71f6"),
    (2, 375, "80b786cceee953330468f0dab3fc1487a88085f5d6e3b3cb667d360b7d69c9c8"),
    (2, 376, "9ac3bfecc943efe1049eed5dbc6bcb843aa812403bced27a71f0bc2eafad0f77"),
];

const POW_BLAKE3: [(u64, u64, u32); 5] = [
    (0x243f_6a88_85a3_08d3, 0x85f9_6854, 33),
    (0x243f_6a88_860e_6d91, 0x1_0000_0022, 34),
    (0x243f_6a88_85a3_08d3, 0xfedc_ba9a_bff5_5815, 36),
    (0x243f_6a8a_8106_3687, 0x1_0000_0000, 33),
    (0x243f_6a8e_365d_eace, 0x8000_0000, 34),
];

const POW_KECCAK256: [(u64, u64, u32); 5] = [
    (0x243f_6a88_85a3_08d3, 0x0287_c8d0, 29),
    (0x243f_6a88_85dd_9e25, 0x1_0000_0015, 28),
    (0x243f_6a88_85a3_08d3, 0xfedc_ba98_8404_c2d0, 28),
    (0x243f_6a88_9eed_659c, 0x1_0000_0000, 28),
    (0x243f_6a88_85a3_08d3, 0xf_da01_1089, 34),
];

const POW_BLAKE3_LADDER_LOW: [(u64, u64, u32); POW_LADDER_ROWS] = [
    (0x243f_6a88_85a3_08d3, 0x1689, 13),
    (0x243f_6a88_85a3_08d3, 0x1_0784, 14),
    (0x243f_6a88_85a3_08d3, 0xd8fd, 15),
    (0x243f_6a88_85a3_08d3, 0x1_061d, 16),
    (0x243f_6a88_85a3_08d3, 0x6d73, 17),
    (0x243f_6a88_85a3_08d3, 0xe_3f26, 18),
    (0x243f_6a88_85a3_08d3, 0xb_bb94, 19),
    (0x243f_6a88_85a3_08d3, 0xd_e624, 20),
    (0x243f_6a88_85a3_08d3, 0x18_af79, 21),
    (0x243f_6a88_85a3_08d3, 0x147_f589, 22),
    (0x243f_6a88_85a3_08d3, 0x28f_0c71, 23),
    (0x243f_6a88_85a3_08d3, 0xbc_115e, 24),
    (0x243f_6a88_85a3_08d3, 0x2c9_0b24, 25),
    (0x243f_6a88_85a3_08d3, 0x19bb_2501, 26),
    (0x243f_6a88_85a3_08d3, 0xb7f_3dbb, 27),
    (0x243f_6a88_85a3_08d3, 0x122_89cb, 28),
    (0x243f_6a88_85a3_08d3, 0x7895_e491, 29),
    (0x243f_6a88_85a3_08d3, 0x6166_b955, 30),
    (0x243f_6a88_85a3_08d5, 0x562e_b6d8, 31),
    (0x243f_6a88_85a3_08d6, 0x9e26_2e68, 32),
];

const POW_BLAKE3_LADDER_HIGH: [(u64, u64, u32); POW_LADDER_ROWS] = [
    (0x243f_6a88_85a3_08d3, 0x1_0000_1818, 13),
    (0x243f_6a88_85a3_08d3, 0x1_0000_093e, 14),
    (0x243f_6a88_85a3_08d3, 0x1_0000_114e, 15),
    (0x243f_6a88_85a3_08d3, 0x1_0008_7217, 16),
    (0x243f_6a88_85a3_08d3, 0x1_0004_0467, 17),
    (0x243f_6a88_85a3_08d3, 0x1_000b_82fc, 18),
    (0x243f_6a88_85a3_08d3, 0x1_0003_2e55, 19),
    (0x243f_6a88_85a3_08d3, 0x1_004d_67c5, 20),
    (0x243f_6a88_85a3_08d3, 0x1_00b3_8326, 21),
    (0x243f_6a88_85a3_08d3, 0x1_006c_a26a, 22),
    (0x243f_6a88_85a3_08d3, 0x1_0058_189d, 23),
    (0x243f_6a88_85a3_08d3, 0x1_021c_11bc, 24),
    (0x243f_6a88_85a3_08d3, 0x1_0560_3381, 25),
    (0x243f_6a88_85a3_08d3, 0x1_0838_3c5a, 26),
    (0x243f_6a88_85a3_08d3, 0x1_1421_0330, 27),
    (0x243f_6a88_85a3_08d3, 0x1_2139_3f31, 28),
    (0x243f_6a88_85a3_08d3, 0x1_28b8_eb8e, 29),
    (0x243f_6a88_85a3_08d3, 0x1_fb6c_77e6, 30),
    (0x243f_6a88_85a3_08d3, 0x1_188e_37b8, 31),
    (0x243f_6a88_85a3_08d3, 0x1_0ef2_a0fd, 32),
];

const POW_KECCAK256_LADDER: [(u64, u64, u32); POW_LADDER_ROWS] = [
    (0x243f_6a88_85a3_08d3, 0x228d, 13),
    (0x243f_6a88_85a3_08d3, 0x2aa8, 14),
    (0x243f_6a88_85a3_08d3, 0x1_e2e2, 15),
    (0x243f_6a88_85a3_08d3, 0x2_afd5, 16),
    (0x243f_6a88_85a3_08d3, 0x2_fb7c, 17),
    (0x243f_6a88_85a3_08d3, 0x150b, 18),
    (0x243f_6a88_85a3_08d3, 0x2_4410, 19),
    (0x243f_6a88_85a3_08d3, 0x41_98a2, 20),
    (0x243f_6a88_85a3_08d3, 0x47_5601, 21),
    (0x243f_6a88_85a3_08d3, 0x88_5bb1, 22),
    (0x243f_6a88_85a3_08d3, 0x103_a81b, 23),
    (0x243f_6a88_85a3_08d3, 0x1bb_1cbb, 24),
    (0x243f_6a88_85a3_08d3, 0x586_105e, 25),
    (0x243f_6a88_85a3_08d3, 0xd4_792d, 26),
    (0x243f_6a88_85a3_08d3, 0xb8b_7492, 27),
    (0x243f_6a88_85a3_08d3, 0xa18_653c, 28),
    (0x243f_6a88_85a3_08d3, 0x287_c8d0, 29),
    (0x243f_6a88_85a3_08d3, 0x8f78_3a3a, 30),
    (0x243f_6a88_85a3_08d3, 0xd08c_7605, 31),
    (0x243f_6a88_85a3_08d6, 0x9457_1226, 32),
];

pub const FIELD_PRODUCTS_128: [(u128, u128, u128); 8] = [
    (
        0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
        0x5555_5555_5555_5555_5555_5555_5555_402f,
    ),
    (
        0x1111_1111_1111_1111_1111_1111_1111_1111,
        0x1111_1111_1111_1111_1111_1111_1111_1111,
        0x8686_8686_8686_8686_8686_8686_8686_8686,
    ),
    (
        0x2222_2222_2222_2222_2222_2222_2222_2222,
        0x8888_8888_8888_8888_8888_8888_8888_8888,
        0x6868_6868_6868_6868_6868_6868_6868_6c58,
    ),
    (
        0x4444_4444_4444_4444_4444_4444_4444_4444,
        0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
        0x9696_9696_9696_9696_9696_9696_9696_99d2,
    ),
    (
        0x8888_8888_8888_8888_8888_8888_8888_8888,
        0x8888_8888_8888_8888_8888_8888_8888_8888,
        0xa1a1_a1a1_a1a1_a1a1_a1a1_a1a1_a1a1_b1e7,
    ),
    (
        0xffff_ffff_0000_0000_ffff_ffff_0000_0000,
        0x0000_0000_ffff_ffff_0000_0000_ffff_ffff,
        0x0000_002b_5555_5555_5555_557e_0000_0000,
    ),
    (
        0x243f_6a88_85a3_08d3_1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0_082e_fa98_ec4e_6c89,
        0x5479_9d8f_d60b_5182_f7c9_0fbe_be76_eb88,
    ),
    (
        0xb7e1_5162_8aed_2a6a_bf71_5880_9cf4_f3c7,
        0x8000_0000_0000_0000_0000_0000_0000_0001,
        0x4c66_52d6_ebe6_5b4f_fd0c_3d66_4aaf_792a,
    ),
];

pub const FIELD_PRODUCTS_256: [([u128; 2], [u128; 2], [u128; 2]); 8] = [
    (
        [0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff],
        [0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff],
        [0x5d55_5555_5555_5555_5555_5555_5555_55af, 0x5555_5555_5555_5555_5555_5555_5555_402f],
    ),
    (
        [0x1111_1111_1111_1111_1111_1111_1111_1111, 0x2222_2222_2222_2222_2222_2222_2222_2222],
        [0x4444_4444_4444_4444_4444_4444_4444_4444, 0x8888_8888_8888_8888_8888_8888_8888_8888],
        [0xc040_4040_4040_4040_4040_4040_4040_451e, 0x6868_6868_6868_6868_6868_6868_6868_6c58],
    ),
    (
        [0x8888_8888_8888_8888_8888_8888_8888_8888, 0x8888_8888_8888_8888_8888_8888_8888_8888],
        [0x8888_8888_8888_8888_8888_8888_8888_8888, 0x8888_8888_8888_8888_8888_8888_8888_8888],
        [0xc8c8_c8c8_c8c8_c8c8_c8c8_c8c8_c8c8_c84e, 0xa1a1_a1a1_a1a1_a1a1_a1a1_a1a1_a1a1_b1e7],
    ),
    (
        [0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff, 0x1111_1111_1111_1111_1111_1111_1111_1111],
        [0x2222_2222_2222_2222_2222_2222_2222_2222, 0x0000_0000_0000_0000_0000_0000_0000_0000],
        [0x4b4b_4b4b_4b4b_4b4b_4b4b_4b4b_4b4b_4ce9, 0x0d0d_0d0d_0d0d_0d0d_0d0d_0d0d_0d0d_0d8b],
    ),
    (
        [0xffff_ffff_0000_0000_ffff_ffff_0000_0000, 0x0000_0000_ffff_ffff_0000_0000_ffff_ffff],
        [0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff, 0x0000_0000_0000_0000_0000_0000_0000_0000],
        [0x5555_557e_0000_002b_5555_557e_0000_1551, 0x0000_002b_5555_557e_0000_002b_5555_557e],
    ),
    (
        [0x243f_6a88_85a3_08d3_1319_8a2e_0370_7344, 0xa409_3822_299f_31d0_082e_fa98_ec4e_6c89],
        [0x4528_21e6_38d0_1377_be54_66cf_34e9_0c6c, 0xc0ac_29b7_c97c_50dd_3f84_d5b5_b547_0917],
        [0xb314_9e7d_dd77_b8ef_309d_2744_f0cc_3b4a, 0x3659_b63b_a77e_29c8_e38a_8f53_3594_8a28],
    ),
    (
        [0xb7e1_5162_8aed_2a6a_bf71_5880_9cf4_f3c7, 0x62e7_160f_38b4_da56_a784_d904_5190_cfef],
        [0xb7e1_5162_8aed_2a6a_bf71_5880_9cf4_f3c7, 0x62e7_160f_38b4_da56_a784_d904_5190_cfef],
        [0x211a_8614_fcc9_82a7_51e2_9e83_33ed_aa28, 0x2a22_e6fb_dc2d_2b39_abe2_1259_4481_ac0f],
    ),
    (
        [0x0000_0000_0000_0000_0000_0000_0000_0000, 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff],
        [0x0000_0000_0000_0000_0000_0000_0000_0000, 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff],
        [0x0800_0000_0000_0000_0000_0000_0000_1580, 0x5555_5555_5555_5555_5555_5555_5555_402f],
    ),
];

pub fn check() -> Result<(), String> {
    check_published()?;
    check_keccak()?;
    check_keccak_permutation()?;
    check_blake3()?;
    check_blake3_tiers()?;
    check_blake3_chunk_counters()?;
    check_xof()?;
    check_rng()?;
    check_hasher::<Blake3>(&HASHER_BLAKE3)?;
    check_hasher::<Keccak256>(&HASHER_KECCAK256)?;
    check_hasher_tiers::<Blake3>(&HASHER_BLAKE3)?;
    check_hasher_tiers::<Keccak256>(&HASHER_KECCAK256)?;
    check_pow::<Blake3>(&POW_BLAKE3, POW_BLAKE3_BITS_MIN)?;
    check_pow::<Keccak256>(&POW_KECCAK256, POW_KECCAK256_BITS_MIN)?;
    check_pow_ladder::<Blake3>(&POW_BLAKE3_LADDER_LOW, 0, u32::MAX as u64)?;
    check_pow_ladder::<Blake3>(&POW_BLAKE3_LADDER_HIGH, 1 << 32, u64::MAX)?;
    check_pow_ladder::<Keccak256>(&POW_KECCAK256_LADDER, 0, u64::MAX)?;
    Ok(())
}

fn input(len_bytes: usize) -> Vec<u8> {
    let bytes: Vec<u8> = (0..len_bytes).map(|index| (index % 251) as u8).collect();
    assert!(bytes.len() == len_bytes);
    bytes
}

fn hex(bytes: &[u8]) -> String {
    let text: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    assert!(text.len() == 2 * bytes.len());
    text
}

fn expect(label: &str, actual: &[u8], expected: &str) -> Result<(), String> {
    assert!(!label.is_empty());
    assert!(expected.len().is_multiple_of(2));
    let actual = hex(actual);
    if actual == expected { Ok(()) } else { Err(format!("{label}: got {actual}, expected {expected}")) }
}

fn check_published() -> Result<(), String> {
    assert!(KECCAK_256[0].0 == 0 && BLAKE3_PLAIN[0].0 == 0);
    expect("keccak256 empty", &keccak::keccak256(&[]), KECCAK_256_EMPTY)?;
    expect("keccak256 empty table", &keccak::keccak256(&[]), KECCAK_256[0].1)?;
    expect("blake3 empty", &blake3::hash(&[]), BLAKE3_EMPTY)?;
    expect("blake3 empty table", &blake3::hash(&[]), BLAKE3_PLAIN[0].1)?;
    expect("blake3 hasher empty", &blake3::Hasher::new().finalize(), BLAKE3_EMPTY)?;
    expect("keccak256 hasher empty", &keccak::Keccak256::new().finalize(), KECCAK_256_EMPTY)
}

fn split_points(len_bytes: usize) -> Vec<usize> {
    let mut points: Vec<usize> = SPLITS.iter().copied().filter(|&split| split <= len_bytes).collect();
    points.push(len_bytes / 2);
    points.push(len_bytes);
    assert!(points.iter().all(|&split| split <= len_bytes));
    assert!(points.len() >= 3);
    points
}

fn check_keccak() -> Result<(), String> {
    const { assert!(keccak::RATE_BYTES == 136) };
    for (len_bytes, expected) in KECCAK_256 {
        let bytes = input(len_bytes);
        expect(&format!("keccak256 len {len_bytes}"), &keccak::keccak256(&bytes), expected)?;
        for split in split_points(len_bytes) {
            let mut hasher = keccak::Keccak256::new();
            hasher.update(&bytes[..split]);
            let snapshot = hasher.clone();
            hasher.update(&bytes[split..]);
            expect(&format!("keccak256 len {len_bytes} split {split}"), &hasher.finalize(), expected)?;
            let mut resumed = snapshot;
            resumed.update(&bytes[split..]);
            expect(&format!("keccak256 len {len_bytes} clone {split}"), &resumed.finalize(), expected)?;
        }
        for piece_len in PIECE_LENS {
            let mut hasher = keccak::Keccak256::new();
            bytes.chunks(piece_len).for_each(|piece| _ = hasher.update(piece));
            expect(&format!("keccak256 len {len_bytes} pieces {piece_len}"), &hasher.finalize(), expected)?;
        }
    }
    Ok(())
}

fn check_keccak_permutation() -> Result<(), String> {
    let mut state = [0u64; keccak::LANES];
    keccak::keccak_f1600(&mut state);
    if state != KECCAK_F1600_ZERO_ONCE {
        return Err("keccak-f[1600] of the zero state".into());
    }
    keccak::keccak_f1600(&mut state);
    if state != KECCAK_F1600_ZERO_TWICE {
        return Err("keccak-f[1600] applied twice to the zero state".into());
    }
    let mut portable = [0u64; keccak::LANES];
    keccak::keccak_f1600_portable(&mut portable);
    keccak::keccak_f1600_portable(&mut portable);
    if portable != KECCAK_F1600_ZERO_TWICE {
        return Err("portable keccak-f[1600] applied twice to the zero state".into());
    }
    let mut accelerated = KECCAK_F1600_ZERO_TWICE;
    keccak::keccak_f1600(&mut accelerated);
    keccak::keccak_f1600_portable(&mut portable);
    if accelerated != portable {
        return Err("keccak-f[1600] backends disagree".into());
    }
    Ok(())
}

fn check_blake3() -> Result<(), String> {
    for (len_bytes, expected) in BLAKE3_PLAIN {
        expect(&format!("blake3 len {len_bytes}"), &blake3::hash(&input(len_bytes)), expected)?;
    }
    for (len_bytes, expected) in BLAKE3_KEYED {
        let bytes = input(len_bytes);
        expect(&format!("blake3 keyed len {len_bytes}"), &blake3::keyed_hash(&KEY, &bytes), expected)?;
        for split in split_points(len_bytes) {
            let mut hasher = blake3::Hasher::new_keyed(&KEY);
            hasher.update(&bytes[..split]);
            let snapshot = hasher.clone();
            hasher.update(&bytes[split..]);
            expect(&format!("blake3 keyed len {len_bytes} split {split}"), &hasher.finalize(), expected)?;
            let mut resumed = snapshot;
            resumed.update(&bytes[split..]);
            expect(&format!("blake3 keyed len {len_bytes} clone {split}"), &resumed.finalize(), expected)?;
        }
        for piece_len in PIECE_LENS {
            let mut hasher = blake3::Hasher::new_keyed(&KEY);
            bytes.chunks(piece_len).for_each(|piece| _ = hasher.update(piece));
            expect(
                &format!("blake3 keyed len {len_bytes} pieces {piece_len}"),
                &hasher.finalize(),
                expected,
            )?;
        }
    }
    Ok(())
}

fn check_blake3_tiers() -> Result<(), String> {
    const { assert!(TIER_UPDATE_LENS[0] == blake3::CHUNK_LEN && TIER_UPDATE_LENS[1] == 9 * blake3::CHUNK_LEN) };
    assert!(BLAKE3_KEYED.iter().any(|row| row.0 == 102400));
    assert!(Isa::available().contains(&Isa::Portable));
    for (len_bytes, expected) in BLAKE3_KEYED {
        let bytes = input(len_bytes);
        for &isa in Isa::available() {
            let label = format!("blake3 keyed len {len_bytes} on tier {}", isa.name());
            expect(&label, &blake3::keyed_hash_with_isa(isa, &KEY, &bytes), expected)?;
            for update_len in TIER_UPDATE_LENS {
                let (head, tail) = bytes.split_at(update_len.min(len_bytes));
                let mut halves = blake3::Hasher::new_keyed(&KEY);
                halves.update_with_isa(isa, head).update_with_isa(isa, tail);
                expect(&format!("{label} split at {update_len}"), &halves.finalize(), expected)?;
                let mut pieces = blake3::Hasher::new_keyed(&KEY);
                bytes.chunks(update_len).for_each(|piece| _ = pieces.update_with_isa(isa, piece));
                expect(&format!("{label} in updates of {update_len} bytes"), &pieces.finalize(), expected)?;
            }
        }
    }
    Ok(())
}

fn check_blake3_chunk_counters() -> Result<(), String> {
    const { assert!(BLAKE3_CHUNK_COUNTER_FIRST + 8 == 1 << 32 && BLAKE3_CHUNK_VALUES.len() == 16) };
    let rows = BLAKE3_CHUNK_VALUES.len();
    let bytes = input(rows * blake3::CHUNK_LEN);
    for &isa in Isa::available() {
        for first in 0..rows {
            let counter = BLAKE3_CHUNK_COUNTER_FIRST + first as u64;
            for count in 1..=rows - first {
                let chunks = &bytes[first * blake3::CHUNK_LEN..(first + count) * blake3::CHUNK_LEN];
                let values = blake3::chunk_chaining_values_with_isa(isa, &KEY, chunks, counter);
                assert!(values.len() == count);
                let expected = &BLAKE3_CHUNK_VALUES[first..first + count];
                if let Some(index) = (0..count).find(|&index| hex(&values[index]) != expected[index]) {
                    let label = format!(
                        "blake3 chunk {index} of {count} from counter {counter:#x} on tier {}",
                        isa.name()
                    );
                    return expect(&label, &values[index], expected[index]);
                }
            }
        }
    }
    Ok(())
}

fn check_xof() -> Result<(), String> {
    assert!(XOF_READ_LENS.iter().sum::<usize>() * 2 == XOF_PREFIX.len());
    let mut hasher = blake3::Hasher::new_keyed(&KEY);
    hasher.update(&input(1025));
    expect("xof prefix is the hash", &hasher.finalize(), &XOF_PREFIX[..64])?;
    let mut reader = hasher.finalize_xof();
    let mut prefix = Vec::new();
    for read_len in XOF_READ_LENS {
        let mut piece = vec![0u8; read_len];
        reader.fill(&mut piece);
        prefix.extend_from_slice(&piece);
    }
    expect("xof prefix", &prefix, XOF_PREFIX)?;
    if reader.position() != prefix.len() as u64 {
        return Err(format!("xof position {} after {} bytes", reader.position(), prefix.len()));
    }
    let mut skipped = vec![0u8; 4064 - prefix.len()];
    reader.fill(&mut skipped);
    let mut middle = vec![0u8; 96];
    let (first, rest) = middle.split_at_mut(31);
    reader.fill(first);
    let (second, third) = rest.split_at_mut(33);
    reader.fill(second);
    reader.fill(third);
    expect("xof at 4064", &middle, XOF_AT_4064)?;
    let mut whole = vec![0u8; 4160];
    hasher.finalize_xof().fill(&mut whole);
    expect("xof whole prefix", &whole[..320], XOF_PREFIX)?;
    expect("xof whole at 4064", &whole[4064..], XOF_AT_4064)
}

fn check_rng() -> Result<(), String> {
    for (seed, expected) in RNG_STREAM {
        let mut rng = Rng::from_seed([seed; 32]);
        let mut stream = Vec::new();
        for _ in 0..expected.len() / 32 {
            let element: Gf2_128 = rng.field();
            let mut bytes = [0u8; 16];
            element.write_bytes(&mut bytes);
            stream.extend_from_slice(&bytes);
        }
        expect(&format!("rng seed {seed}"), &stream, expected)?;
        let mut direct = vec![0u8; stream.len()];
        blake3::Hasher::new_keyed(&[seed; 32]).finalize_xof().fill(&mut direct);
        expect(&format!("rng seed {seed} xof"), &direct, expected)?;
    }
    let (mut rng, mut narrow) = (Rng::from_seed([7; 32]), Rng::from_seed([7; 32]));
    for (bound, expected) in RNG_BELOW {
        let draw = rng.below_u64(bound);
        if draw != expected || draw >= bound {
            return Err(format!("rng below {bound}: got {draw}, expected {expected}"));
        }
        let same = match usize::try_from(bound) {
            Ok(bound) => narrow.below(bound) as u64,
            Err(_) => narrow.below_u64(bound),
        };
        if same != draw {
            return Err(format!("rng below {bound}: the usize draw is {same}, the u64 draw is {draw}"));
        }
    }
    Ok(())
}

pub fn entropy_seeds_differ() -> Result<(), String> {
    const STREAMS: usize = 4;
    let first_bytes = |mut rng: Rng| {
        let element: Gf2_128 = rng.field();
        let mut bytes = [0u8; 16];
        element.write_bytes(&mut bytes);
        bytes
    };
    let mut streams: Vec<[u8; 16]> = (0..STREAMS).map(|_| first_bytes(Rng::from_entropy())).collect();
    assert_eq!(streams.len(), STREAMS);
    let seeded = [first_bytes(Rng::from_seed([0; 32])), first_bytes(Rng::from_seed([0xff; 32]))];
    if streams.iter().any(|stream| seeded.contains(stream)) {
        return Err("an entropy seed is a constant".into());
    }
    streams.sort_unstable();
    streams.dedup();
    if streams.len() != STREAMS {
        return Err(format!("{STREAMS} entropy seeds give {} streams", streams.len()));
    }
    Ok(())
}

fn check_hasher<H: Hasher>(table: &[(usize, usize, &str)]) -> Result<(), String> {
    assert!(table.len() >= DOMAINS.len() * 3);
    assert!(table.iter().all(|row| row.0 < DOMAINS.len() && row.2.len() == 64));
    for &(domain_index, len_bytes, expected) in table {
        let domain = DOMAINS[domain_index];
        let bytes = input(len_bytes);
        let label = format!("{} {domain:?} len {len_bytes}", H::NAME);
        expect(&label, &H::hash(domain, &bytes), expected)?;
        for split in split_points(len_bytes) {
            let mut hasher = H::new(domain);
            hasher.update(&bytes[..split]);
            let mut other = hasher.clone();
            hasher.update(&bytes[split..]);
            expect(&format!("{label} split {split}"), &hasher.finalize(), expected)?;
            other.update(&bytes[split..]);
            other.update(&[0]);
            if hex(&other.finalize()) == expected {
                return Err(format!("{label} split {split}: an extra byte does not change the digest"));
            }
        }
    }
    Ok(())
}

fn check_hasher_tiers<H: Hasher>(table: &[(usize, usize, &str)]) -> Result<(), String> {
    assert!(table.len() >= DOMAINS.len() * 3);
    assert!(table.iter().all(|row| row.0 < DOMAINS.len() && row.2.len() == 64));
    for &(domain_index, len_bytes, expected) in table {
        let domain = DOMAINS[domain_index];
        let bytes = input(len_bytes);
        let lanes = bytes.repeat(BATCH_LANES_MAX);
        for &isa in Isa::available() {
            let label = format!("{} {domain:?} len {len_bytes} on tier {}", H::NAME, isa.name());
            expect(&label, &kernels::hash::<H>(isa, domain, &bytes), expected)?;
            for count in 1..=BATCH_LANES_MAX {
                let mut out = vec![[0u8; 32]; count];
                let inputs = &lanes[..count * len_bytes];
                kernels::hash_equal_len_batch::<H>(isa, domain, inputs, len_bytes, &mut out);
                if let Some(lane) = out.iter().position(|digest| hex(digest) != expected) {
                    return expect(
                        &format!("{label}, lane {lane} of a batch of {count}"),
                        &out[lane],
                        expected,
                    );
                }
            }
        }
    }
    Ok(())
}

fn pow_seed(seed_word: u64) -> Digest {
    let mut seed = [0u8; 32];
    for word in seed.as_chunks_mut::<8>().0 {
        *word = seed_word.to_le_bytes();
    }
    assert!(seed[..8] == seed[24..] && seed[..8] == seed_word.to_le_bytes());
    seed
}

fn expect_nonce<H: Hasher>(
    isa: Isa,
    seed_word: u64,
    bits: u32,
    start: u64,
    count: usize,
    expected: Option<u64>,
) -> Result<(), String> {
    assert!(bits <= 64 && count >= 1);
    assert!(start <= u64::MAX - (count as u64 - 1));
    let found = kernels::find_pow_nonce::<H>(isa, &pow_seed(seed_word), bits, start, count);
    if found == expected {
        return Ok(());
    }
    Err(format!(
        "{} proof of work seed {seed_word:#x} on tier {}: the first nonce of {bits} bits among {count} from {start:#x} is {found:?}, expected {expected:?}",
        H::NAME,
        isa.name()
    ))
}

fn check_pow<H: Hasher>(table: &[(u64, u64, u32)], bits_min: u32) -> Result<(), String> {
    assert!(!table.is_empty() && bits_min >= 1);
    assert!(table.iter().all(|row| row.1 >= POW_WINDOW && row.1 <= u64::MAX - POW_WINDOW));
    let window = POW_WINDOW as usize;
    for &(seed_word, nonce, bits) in table {
        assert!(bits >= bits_min && bits < 64);
        for &isa in Isa::available() {
            let scored = kernels::pow_bits::<H>(isa, &pow_seed(seed_word), nonce);
            if scored != bits {
                return Err(format!(
                    "{} proof of work seed {seed_word:#x} nonce {nonce:#x} on tier {}: {scored} bits, expected {bits}",
                    H::NAME,
                    isa.name()
                ));
            }
            for back in 0..=window {
                let start = nonce - back as u64;
                expect_nonce::<H>(isa, seed_word, bits, start, back + 1, Some(nonce))?;
                expect_nonce::<H>(isa, seed_word, bits, start, back + 1 + window, Some(nonce))?;
                expect_nonce::<H>(isa, seed_word, bits + 1, start, back + 1, None)?;
                expect_nonce::<H>(isa, seed_word, bits + 1, start, back + 1 + window, None)?;
                if back >= 1 {
                    expect_nonce::<H>(isa, seed_word, bits, start, back, None)?;
                }
            }
        }
    }
    Ok(())
}

fn check_pow_ladder<H: Hasher>(
    table: &[(u64, u64, u32); POW_LADDER_ROWS],
    nonce_min: u64,
    nonce_max: u64,
) -> Result<(), String> {
    const { assert!(POW_LADDER_BITS_MIN + POW_LADDER_ROWS as u32 == POW_LADDER_BITS_MAX + 1) };
    const { assert!(POW_BLAKE3_BITS_MIN <= POW_LADDER_BITS_MAX + 1) };
    const { assert!(POW_KECCAK256_BITS_MIN <= POW_LADDER_BITS_MAX + 1) };
    assert!(nonce_min <= nonce_max);
    for (index, &(_, nonce, bits)) in table.iter().enumerate() {
        assert!(bits == POW_LADDER_BITS_MIN + index as u32);
        assert!(nonce >= POW_WINDOW && nonce - POW_WINDOW >= nonce_min);
        assert!(nonce <= u64::MAX - POW_WINDOW && nonce + POW_WINDOW <= nonce_max);
    }
    check_pow::<H>(table, POW_LADDER_BITS_MIN)
}
