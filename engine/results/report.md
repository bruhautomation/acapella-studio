| engine | mode | block | callbacks | mean cb ms | slowest cb ms | max gap ms | gaps > 2x | xruns | CPU % of 1 core | out latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| current | exclusive | 128 | 22,200 | 0.143 | 24.13 | 57.6 | 1702 | 0 | 65.0 | – |
| current | exclusive | 256 | 10,554 | 0.312 | 192.49 | 500.5 | 194 | 0 | 55.9 | – |
| current | exclusive | 512 | 5,571 | 0.239 | 23.95 | 45.7 | 14 | 0 | 61.9 | – |
| Tracktion | shared low-latency | 480 | 2,907 | 0.069 | 0.20 | 10.7 | 0 | – | 3.1 | 10.0 |
| Tracktion | shared low-latency | 480 | 2,909 | 0.065 | 0.12 | 10.8 | 0 | – | 2.8 | 10.0 |
| Tracktion | shared low-latency | 480 | 2,908 | 0.065 | 0.25 | 10.7 | 0 | – | 3.5 | 10.0 |
| current | shared | 128 | 22,342 | 0.101 | 22.49 | 60.2 | 5923 | 0 | 61.2 | – |
| current | shared | 256 | 11,176 | 0.161 | 22.18 | 36.0 | 1059 | 0 | 57.9 | – |
| current | shared | 512 | 5,589 | 0.201 | 25.06 | 42.5 | 38 | 0 | 57.6 | – |
| Tracktion | shared | 480 | 5,917 | 0.079 | 0.17 | 10.8 | 0 | – | 3.9 | 10.0 |
| Tracktion | shared | 256 | 11,094 | 0.047 | 0.17 | 10.8 | 350 | – | 4.9 | 5.3 |
| Tracktion | shared | 512 | 5,547 | 0.069 | 0.18 | 20.8 | 0 | – | 4.2 | 10.7 |
| Tracktion in the app, real FX | shared | 480 | 5,816 | 0.237 | 0.67 | 11.6 | 0 | 0 | 12.2 | 10.0 |
| Tracktion in the app, real FX | shared | 256 | 10,905 | 0.157 | 1.15 | 10.9 | 2 | 0 | 15.6 | 5.3 |
| Tracktion in the app, real FX | shared | 512 | 5,452 | 0.253 | 1.05 | 20.2 | 0 | 0 | 13.6 | 10.7 |

Change -> heard at the output, ms (median, max). Effects: change -> applied (server: made on the message thread; current: re-rendered mix swapped in).

| engine / block | fader -40 dB | fader back | mute | unmute | EQ on/off applied |
|---|---|---|---|---|---|
| current, excl, 128 | 3,497 (max 3,883) | 287 (max 291) | 1,021 (max 1,022) | 281 (max 288) | 10,212 (max 10,504) |
| current, excl, 256 | 9,047 | 345 | 1,032 | 792 | 31,912 |
| current, excl, 512 | 3,451 (max 3,888) | 280 (max 289) | 1,022 (max 1,028) | 281 (max 287) | 9,498 (max 10,037) |
| Tracktion, shared LL, 480 | 55.5 (max 58.9) | 7.6 (max 10.8) | 13.1 (max 17.0) | 6.2 (max 8.6) | 0.3 (max 0.9) |
| Tracktion, shared LL, 480 | 57.5 (max 57.8) | 3.9 (max 13.4) | 18.0 (max 18.9) | 3.3 (max 4.1) | 0.3 (max 0.9) |
| Tracktion, shared LL, 480 | 53.2 (max 55.6) | 11.5 (max 16.4) | 13.8 (max 16.7) | 6.7 (max 8.8) | 0.3 (max 0.9) |
| current, shared, 128 | 6,020 (max 9,026) | 306 (max 337) | 1,008 (max 1,011) | 279 (max 279) | 10,476 (max 10,762) |
| current, shared, 256 | 5,944 (max 8,958) | 419 (max 434) | 1,002 (max 1,010) | 273 (max 274) | 10,352 (max 10,635) |
| current, shared, 512 | 5,958 (max 8,977) | 329 (max 339) | 1,002 (max 1,005) | 286 (max 288) | 10,309 (max 10,555) |
| Tracktion, shared, 480 | 53.9 (max 55.0) | 9.2 (max 19.4) | 14.2 (max 14.8) | 9.0 (max 10.5) | 0.3 (max 1.0) |
| Tracktion, shared, 256 | 49.9 (max 59.7) | 7.6 (max 13.5) | 2.6 (max 18.5) | 6.7 (max 9.0) | 0.3 (max 0.9) |
| Tracktion, shared, 512 | 54.8 (max 69.0) | 3.0 (max 12.0) | 16.5 (max 28.3) | 3.3 (max 10.2) | 0.3 (max 0.9) |
| Tracktion in the app, real FX, shared, 480 | 184.5 (max 219.7) | 12.4 (max 25.8) | 172.4 (max 236.6) | 12.5 (max 15.7) | 16.7 (max 32.0) |
| Tracktion in the app, real FX, shared, 256 | 184.2 (max 220.0) | 11.5 (max 15.4) | 172.8 (max 236.2) | 13.2 (max 17.7) | 15.1 (max 29.1) |
| Tracktion in the app, real FX, shared, 512 | 192.7 (max 223.4) | 14.8 (max 26.3) | 177.5 (max 187.6) | 9.8 (max 15.2) | 17.9 (max 32.2) |

Tracktion command round trip: median 0.32 ms, max 0.82 ms over 147 commands
