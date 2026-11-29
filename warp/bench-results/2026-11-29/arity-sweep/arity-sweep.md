# Arity sweep

Times are medians (s/ms/us/ns); size units k and M are decimal bytes.
† denotes recursive fan-in 16 after a single-layer capacity failure. `--` denotes a missing or invalid lane.

## Proving time

| Relation | k or h | N | Independent WHIR | WARP 2 | WARP 8 | WARP N | Recursive 2 | Recursive 8 | Recursive N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boolean | 8 | 8 | 1.8ms | 7.44ms | 1.75ms | 1.75ms | 2.29s | 450ms | 450ms |
| boolean | 8 | 16 | 2.8ms | 15.9ms | -- | 1.81ms | 5.03s | 1.49s | 933ms |
| boolean | 8 | 32 | 5.62ms | 33.8ms | -- | 1.81ms | 10.3s | 3.06s | 2.09s |
| boolean | 8 | 64 | 11.3ms | 69.8ms | 10.6ms | 2.46ms | 20.4s | 5.99s | 4.37s |
| boolean | 12 | 8 | 8ms | 28.1ms | 5.62ms | 5.62ms | 2.61s | 953ms | 953ms |
| boolean | 12 | 16 | 15.9ms | 60.8ms | -- | 7.28ms | 5.59s | 2.4s | 2.04s |
| boolean | 12 | 32 | 37.4ms | 116ms | -- | 10.2ms | 11.3s | 4.79s | 4.38s |
| boolean | 12 | 64 | 72.7ms | 238ms | 46.8ms | 13.2ms | 23.1s | 9.58s | 9.35s |
| boolean | 16 | 8 | 61.1ms | 186ms | 53.2ms | 53.2ms | 2.8s | 1.08s | 1.08s |
| boolean | 16 | 16 | 122ms | 403ms | -- | 67.7ms | 5.89s | 2.62s | 2.29s |
| boolean | 16 | 32 | 240ms | 839ms | -- | 101ms | 12.2s | 5.15s | 4.87s |
| boolean | 16 | 64 | 442ms | 1.71s | 422ms | 190ms | 24.4s | 10.3s | 10.5s |
| fibonacci | 12 | 8 | 14.2ms | 48.6ms | 11.6ms | 11.6ms | 2.6s | 959ms | 959ms |
| fibonacci | 12 | 16 | 35.6ms | 84.1ms | -- | 16.2ms | 5.49s | 2.42s | 2.03s |
| fibonacci | 12 | 32 | 74.2ms | 185ms | -- | 25.4ms | 11.2s | 4.71s | 4.39s |
| fibonacci | 12 | 64 | 123ms | 383ms | 94.8ms | 30.3ms | 22.7s | 9.6s | 9.46s |
| fibonacci | 16 | 8 | 98.2ms | 401ms | 123ms | 123ms | 2.86s | 1.1s | 1.1s |
| fibonacci | 16 | 16 | 183ms | 861ms | -- | 158ms | 6.14s | 2.63s | 2.31s |
| fibonacci | 16 | 32 | 386ms | 1.79s | -- | 258ms | 12.3s | 5.2s | 5s |
| fibonacci | 16 | 64 | 742ms | 3.66s | 1.05s | 457ms | 24.2s | 10.3s | 10.6s |
| poseidon2 | 10 | 8 | 184ms | 691ms | 183ms | 183ms | 2.75s | 1.08s | 1.08s |
| poseidon2 | 10 | 16 | 398ms | 1.47s | -- | 254ms | 6.04s | 2.58s | 2.34s |
| poseidon2 | 10 | 32 | 808ms | 3.04s | -- | 416ms | 12s | 5.08s | 4.84s |
| poseidon2 | 10 | 64 | 1.52s | 6.18s | 1.7s | 733ms | 24.6s | 10.1s | 10.5s |
| poseidon2 | 12 | 8 | 616ms | 2.59s | 689ms | 689ms | 3.34s | 1.68s | 1.68s |
| poseidon2 | 12 | 16 | 1.2s | 5.44s | -- | 934ms | 7.16s | 3.83s | 3.44s |
| poseidon2 | 12 | 32 | 2.49s | 11.1s | -- | 1.65s | 14.4s | 7.48s | 7.44s |
| poseidon2 | 12 | 64 | 4.9s | 22s | 6.48s | 2.79s | 28.7s | 14.5s | 14.1s† |
| keccak | 5 | 8 | 208ms | 416ms | 126ms | 126ms | 3.68s | 2.64s | 2.64s |
| keccak | 5 | 16 | 416ms | 854ms | -- | 165ms | 7.52s | 5.4s | 5.61s |
| keccak | 5 | 32 | 781ms | 1.76s | -- | 255ms | 15.2s | 10.2s | 12.2s |
| keccak | 5 | 64 | 1.56s | 3.44s | 962ms | 431ms | 30.4s | 19.9s | 19.1s† |
| keccak | 8 | 8 | 1.08s | 2.81s | 779ms | 779ms | 5.41s | 3.76s | 3.76s |
| keccak | 8 | 16 | 2.18s | 5.86s | -- | 1.03s | 11.1s | 7.57s | 8.07s |
| keccak | 8 | 32 | 4.32s | 11.4s | -- | 1.75s | 22.1s | 14.2s | 15.2s† |
| keccak | 8 | 64 | 8.69s | 24.3s | 6.95s | 2.94s | 43.5s | 28s | 28.4s† |

## Verification time

| Relation | k or h | N | Independent WHIR | WARP 2 | WARP 8 | WARP N | Recursive 2 | Recursive 8 | Recursive N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boolean | 8 | 8 | 1.37ms | 8.63ms | 1ms | 1ms | 7.65ms | 7.66ms | 7.66ms |
| boolean | 8 | 16 | 2.75ms | 18.4ms | -- | 1.08ms | 7.54ms | 7.78ms | 7.91ms |
| boolean | 8 | 32 | 5.5ms | 39.3ms | -- | 1.21ms | 8.71ms | 7.85ms | 8.29ms |
| boolean | 8 | 64 | 12.1ms | 79.2ms | 11.2ms | 1.64ms | 7.8ms | 8ms | 8.25ms |
| boolean | 12 | 8 | 5.73ms | 13ms | 2.18ms | 2.18ms | 7.55ms | 7.94ms | 7.94ms |
| boolean | 12 | 16 | 10.9ms | 25.5ms | -- | 2.13ms | 7.68ms | 7.74ms | 8.06ms |
| boolean | 12 | 32 | 21.9ms | 53.3ms | -- | 2.27ms | 7.66ms | 8.21ms | 8.18ms |
| boolean | 12 | 64 | 43.6ms | 107ms | 16.1ms | 2.66ms | 7.73ms | 7.93ms | 8.44ms |
| boolean | 16 | 8 | 8.19ms | 17.4ms | 3.99ms | 3.99ms | 7.73ms | 8.25ms | 8.25ms |
| boolean | 16 | 16 | 16.2ms | 33ms | -- | 4.04ms | 7.72ms | 7.59ms | 8.01ms |
| boolean | 16 | 32 | 32.4ms | 66.5ms | -- | 4.26ms | 7.76ms | 8.32ms | 8.16ms |
| boolean | 16 | 64 | 64.5ms | 139ms | 20.9ms | 4.63ms | 7.79ms | 8.2ms | 8.49ms |
| fibonacci | 12 | 8 | 6.59ms | 13.1ms | 2.33ms | 2.33ms | 7.62ms | 8.16ms | 8.16ms |
| fibonacci | 12 | 16 | 13.1ms | 27.7ms | -- | 2.4ms | 7.87ms | 7.65ms | 8.42ms |
| fibonacci | 12 | 32 | 26.9ms | 56.5ms | -- | 2.67ms | 7.57ms | 7.84ms | 8.43ms |
| fibonacci | 12 | 64 | 53.1ms | 113ms | 17.3ms | 3.02ms | 7.56ms | 8.07ms | 8.47ms |
| fibonacci | 16 | 8 | 10.7ms | 19.1ms | 5.89ms | 5.89ms | 7.8ms | 7.74ms | 7.74ms |
| fibonacci | 16 | 16 | 19.4ms | 41.2ms | -- | 5.55ms | 7.71ms | 7.51ms | 8.18ms |
| fibonacci | 16 | 32 | 40.4ms | 73.6ms | -- | 6.93ms | 7.85ms | 8.38ms | 9.29ms |
| fibonacci | 16 | 64 | 78.5ms | 145ms | 23.7ms | 6.71ms | 7.8ms | 7.86ms | 8.44ms |
| poseidon2 | 10 | 8 | 13.6ms | 22.6ms | 8.48ms | 8.48ms | 7.89ms | 8ms | 8ms |
| poseidon2 | 10 | 16 | 23.6ms | 42.9ms | -- | 9.09ms | 7.71ms | 7.76ms | 8.18ms |
| poseidon2 | 10 | 32 | 45.9ms | 78.8ms | -- | 8.86ms | 8.16ms | 7.85ms | 8.38ms |
| poseidon2 | 10 | 64 | 90.3ms | 153ms | 27.4ms | 9.15ms | 7.97ms | 7.89ms | 8.65ms |
| poseidon2 | 12 | 8 | 13.1ms | 43.2ms | 26.8ms | 26.8ms | 7.54ms | 7.73ms | 7.73ms |
| poseidon2 | 12 | 16 | 26.2ms | 62.8ms | -- | 27.6ms | 8.07ms | 7.74ms | 7.87ms |
| poseidon2 | 12 | 32 | 52.4ms | 106ms | -- | 26.4ms | 7.8ms | 7.79ms | 8.4ms |
| poseidon2 | 12 | 64 | 106ms | 184ms | 47.9ms | 28.7ms | 7.84ms | 7.9ms | 8.07ms† |
| keccak | 5 | 8 | 28.6ms | 21.2ms | 7.9ms | 7.9ms | 7.92ms | 8ms | 8ms |
| keccak | 5 | 16 | 57.5ms | 40.1ms | -- | 7.86ms | 7.48ms | 8.18ms | 8.11ms |
| keccak | 5 | 32 | 116ms | 73.6ms | -- | 8.1ms | 7.69ms | 8.08ms | 8.55ms |
| keccak | 5 | 64 | 235ms | 147ms | 26.2ms | 8.91ms | 7.88ms | 8.34ms | 8.3ms† |
| keccak | 8 | 8 | 31.1ms | 44.1ms | 30ms | 30ms | 7.79ms | 7.93ms | 7.93ms |
| keccak | 8 | 16 | 64.7ms | 67.2ms | -- | 29ms | 8.32ms | 8.05ms | 8.49ms |
| keccak | 8 | 32 | 124ms | 106ms | -- | 28.9ms | 8.85ms | 8.16ms | 7.94ms† |
| keccak | 8 | 64 | 250ms | 185ms | 54.1ms | 29.5ms | 7.74ms | 8.55ms | 7.96ms† |

## Proof size

| Relation | k or h | N | Independent WHIR | WARP 2 | WARP 8 | WARP N | Recursive 2 | Recursive 8 | Recursive N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boolean | 8 | 8 | 82k | 461k | 51k | 51k | 261k | 257k | 257k |
| boolean | 8 | 16 | 164k | 1.01M | -- | 54k | 260k | 261k | 275k |
| boolean | 8 | 32 | 328k | 2.11M | -- | 60k | 261k | 280k | 292k |
| boolean | 8 | 64 | 656k | 4.32M | 623k | 72k | 259k | 296k | 310k |
| boolean | 12 | 8 | 363k | 662k | 109k | 109k | 261k | 277k | 277k |
| boolean | 12 | 16 | 725k | 1.40M | -- | 112k | 262k | 262k | 291k |
| boolean | 12 | 32 | 1.45M | 2.89M | -- | 118k | 261k | 281k | 311k |
| boolean | 12 | 64 | 2.90M | 5.85M | 873k | 131k | 261k | 296k | 328k |
| boolean | 16 | 8 | 542k | 840k | 144k | 144k | 261k | 277k | 277k |
| boolean | 16 | 16 | 1.08M | 1.77M | -- | 147k | 259k | 261k | 293k |
| boolean | 16 | 32 | 2.17M | 3.64M | -- | 154k | 261k | 281k | 308k |
| boolean | 16 | 64 | 4.34M | 7.37M | 1.10M | 166k | 261k | 295k | 329k |
| fibonacci | 12 | 8 | 399k | 707k | 116k | 116k | 261k | 278k | 278k |
| fibonacci | 12 | 16 | 799k | 1.50M | -- | 120k | 260k | 262k | 292k |
| fibonacci | 12 | 32 | 1.60M | 3.08M | -- | 126k | 261k | 280k | 309k |
| fibonacci | 12 | 64 | 3.19M | 6.24M | 931k | 139k | 259k | 297k | 328k |
| fibonacci | 16 | 8 | 582k | 885k | 152k | 152k | 260k | 276k | 276k |
| fibonacci | 16 | 16 | 1.17M | 1.87M | -- | 155k | 261k | 262k | 292k |
| fibonacci | 16 | 32 | 2.33M | 3.83M | -- | 161k | 260k | 279k | 311k |
| fibonacci | 16 | 64 | 4.66M | 7.75M | 1.16M | 174k | 262k | 297k | 329k |
| poseidon2 | 10 | 8 | 663k | 894k | 161k | 161k | 262k | 279k | 279k |
| poseidon2 | 10 | 16 | 1.33M | 1.88M | -- | 164k | 260k | 261k | 292k |
| poseidon2 | 10 | 32 | 2.65M | 3.84M | -- | 171k | 261k | 280k | 311k |
| poseidon2 | 10 | 64 | 5.30M | 7.77M | 1.17M | 183k | 260k | 295k | 329k |
| poseidon2 | 12 | 8 | 771k | 986k | 181k | 181k | 261k | 281k | 281k |
| poseidon2 | 12 | 16 | 1.54M | 2.06M | -- | 184k | 260k | 261k | 296k |
| poseidon2 | 12 | 32 | 3.08M | 4.22M | -- | 191k | 259k | 280k | 317k |
| poseidon2 | 12 | 64 | 6.17M | 8.52M | 1.28M | 203k | 261k | 295k | 292k† |
| keccak | 5 | 8 | 1.48M | 957k | 260k | 260k | 259k | 292k | 292k |
| keccak | 5 | 16 | 2.96M | 1.89M | -- | 263k | 260k | 276k | 310k |
| keccak | 5 | 32 | 5.92M | 3.76M | -- | 270k | 261k | 292k | 330k |
| keccak | 5 | 64 | 11.83M | 7.50M | 1.22M | 282k | 261k | 311k | 293k† |
| keccak | 8 | 8 | 1.63M | 1.09M | 287k | 287k | 261k | 297k | 297k |
| keccak | 8 | 16 | 3.25M | 2.17M | -- | 291k | 261k | 276k | 317k |
| keccak | 8 | 32 | 6.50M | 4.32M | -- | 297k | 262k | 293k | 276k† |
| keccak | 8 | 64 | 13.00M | 8.63M | 1.39M | 310k | 260k | 311k | 293k† |
