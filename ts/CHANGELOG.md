# Changelog

## [1.13.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.12.0...eunoia-npm-v1.13.0) (2026-12-19)

### Features

- **ts:** default SVG labels to bold ([`b2e48cb`](https://github.com/jolars/eunoia/commit/b2e48cb814b0c964dc23721ce09435c729a6f3f8))

### Dependencies

- updated eunoia to v1.12.1

## [1.12.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.11.0...eunoia-npm-v1.12.0) (2026-12-17)

### Dependencies

- updated eunoia to v1.12.0

## [1.11.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.10.2...eunoia-npm-v1.11.0) (2026-12-17)

### Features

- **plotting:** default to coverage-based glyph placement ([`f3a7413`](https://github.com/jolars/eunoia/commit/f3a7413d8bb1ab81761120e842491bbdc67b2be7))
- **plotting:** simplify label placement modes ([`efcb8d1`](https://github.com/jolars/eunoia/commit/efcb8d1fae6b69343b87041e446f36c387a97e58))
- **plotting:** place callouts in nearby clear space ([`256bac7`](https://github.com/jolars/eunoia/commit/256bac7a2534a381a1bb7b2d25b9dfdfacf7e9ad))

### Bug Fixes

- **plotting:** shorten straight leaders where clearance permits ([`d2c8b01`](https://github.com/jolars/eunoia/commit/d2c8b0110421f422c66e111b1f160a16d02c4903))
- **svg:** draw leaders beneath their attachment edge ([`9c7109c`](https://github.com/jolars/eunoia/commit/9c7109cc775348396b7dc7ac7d6c01c9f6d9af62))
- **plotting:** bound straight leader detours around labels ([`a525664`](https://github.com/jolars/eunoia/commit/a52566427719c6de4f6c96366430fda27ac4065f))
- **plotting:** maximize clearance around interior label boxes ([`ffce464`](https://github.com/jolars/eunoia/commit/ffce464405429e024d2e34f8282ba77d83e7f734))
- **plotting:** shorten crowded straight leaders near the diagram edge ([`e5ca80a`](https://github.com/jolars/eunoia/commit/e5ca80a40ee338d112e305a5711a111543ebe359))
- **svg:** center region text on label placements ([`4f473b8`](https://github.com/jolars/eunoia/commit/4f473b8da0990cbe4bbdf958974791c2dc04e651))
- **plotting:** search nearby gaps in existing leader strategies ([`309b6ad`](https://github.com/jolars/eunoia/commit/309b6add4a312c8b525a2486e40ec36184d53b04))
- **ts:** preserve explicit zeros in inclusive inputs ([`a8bad75`](https://github.com/jolars/eunoia/commit/a8bad75ed2b51162687b845637f92b70605a8d53))
- **spec:** reject nonfinite complement values ([`011dca8`](https://github.com/jolars/eunoia/commit/011dca8149118138d866c22be41b7a4387fb19f3))
- **spec:** reject invalid set and intersection sizes ([`dfc2347`](https://github.com/jolars/eunoia/commit/dfc23479f2c9ae4cc3412bae791cf4fd96837557))

### Dependencies

- updated eunoia to v1.11.0

## [1.10.2](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.10.1...eunoia-npm-v1.10.2) (2026-11-11)

### Bug Fixes

- **plotting:** keep nested labels inside enclosing sets ([`ee0b803`](https://github.com/jolars/eunoia/commit/ee0b8034a58803598b2482397b8b3aa0f7da16d3))

### Dependencies

- updated eunoia to v1.10.2

## [1.10.1](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.10.0...eunoia-npm-v1.10.1) (2026-10-28)

### Bug Fixes

- **plotting:** reduce leader traversal through regions ([`41f1359`](https://github.com/jolars/eunoia/commit/41f13590913b2cee6e979bae8dabac73349a2652))

### Dependencies

- updated eunoia to v1.10.1

## [1.10.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.9.0...eunoia-npm-v1.10.0) (2026-10-21)

### Features

- **plotting:** add rectangular glyph grid ([`d497b8d`](https://github.com/jolars/eunoia/commit/d497b8d0147bfcf6d7fd5c1a287b46c616a58530))
- **plotting:** add low-discrepancy glyph layout ([`7163758`](https://github.com/jolars/eunoia/commit/7163758b8c06f73e163bd74f6ed797be9cc40753))
- **plotting:** separate glyph boundary spacing ([`ec63050`](https://github.com/jolars/eunoia/commit/ec63050ce5d100ecde594804abda69b4769a5bfa))
- **web:** add whole-region member callouts ([`fae7882`](https://github.com/jolars/eunoia/commit/fae78824a60fe5e33971010b0607a19f2e316ed3))
- **plotting:** add balanced member rows ([`c0737eb`](https://github.com/jolars/eunoia/commit/c0737ebfb6f150fd94b9591e7bc10f09bc27d536)), refs [#133](https://github.com/jolars/eunoia/issues/133)
- **plotting:** add strict obstacle packing ([`50ae0f0`](https://github.com/jolars/eunoia/commit/50ae0f00ed6ff8b09aa4e96e60e62afdc142bb86)), refs [#133](https://github.com/jolars/eunoia/issues/133)

### Bug Fixes

- **ts:** render complement regions white ([`e7f462b`](https://github.com/jolars/eunoia/commit/e7f462b61b8980d7a144b0603a460fdad88f569b))

### Performance Improvements

- **ts:** avoid cloning unused WASM handles ([`c6c2652`](https://github.com/jolars/eunoia/commit/c6c2652df18e9658c65fbc7d3e3429299a1f5bb8))

### Dependencies

- updated eunoia to v1.10.0

## [1.9.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.8.0...eunoia-npm-v1.9.0) (2026-08-21)

### Features
- **plotting:** add exterior set-label placement ([`1f09e0d`](https://github.com/jolars/eunoia/commit/1f09e0d2588e1eb8ceec7666209f67e9aec1dfd2))
- **web:** add quantities and glyphs to app ([`b1d8aad`](https://github.com/jolars/eunoia/commit/b1d8aad9d9027e1d9505ee4e0c802f8610ac16bb))
- **ts:** render member-label glyph boxes in toSvg ([`0a29be2`](https://github.com/jolars/eunoia/commit/0a29be20e856c409ec3c00a23a5f77f6f3b53ff4))
- **ts:** add placeGlyphBoxesForRegions ([`64c92d0`](https://github.com/jolars/eunoia/commit/64c92d027b16502cae1bbfe5ddc30fee222f4ddf))
- **ts:** color glyphs from their region and give them edges ([`f41b85d`](https://github.com/jolars/eunoia/commit/f41b85dc272cbc698bf3697bcb940107d0b7e1f2))
- **plotting:** keep glyphs clear of label boxes ([`eb8c850`](https://github.com/jolars/eunoia/commit/eb8c8502c682bbf609637dd3aba981e1dc6b4e29))
- add eulerGlyphs-style glyph placement ([`3665c2e`](https://github.com/jolars/eunoia/commit/3665c2ecbd536ec461db418050579708f69a8033))

### Bug Fixes
- **plotting:** keep glyphs clear of region edges ([`badf54a`](https://github.com/jolars/eunoia/commit/badf54a1d517a012ad7159cded863ddf2a29b9de))

### Dependencies
- updated eunoia to v1.9.0

## [1.8.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.7.0...eunoia-npm-v1.8.0) (2026-07-15)

### Features
- **ts:** add tooltip and data hooks to SVG serializer ([`449067d`](https://github.com/jolars/eunoia/commit/449067da580956aa13b54b0040cf4f53582ae91f))
- **plotting:** add matched exterior label placement ([`e76314b`](https://github.com/jolars/eunoia/commit/e76314b702919d8929deb539f0570d2ec244d7e4))

### Dependencies
- updated eunoia to v1.8.0

## [1.7.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.6.0...eunoia-npm-v1.7.0) (2026-06-30)

### Features
- **web:** add a legend entry for the complement ([`c56faea`](https://github.com/jolars/eunoia/commit/c56faea5c53b3fb5e631c7992a8f3bd773d5f400))

### Dependencies
- updated eunoia to v1.7.0

## [1.6.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.5.0...eunoia-npm-v1.6.0) (2026-06-26)

### Features
- **shapes:** add RotatedRectangle shape with derivative-free fitting ([`254adbd`](https://github.com/jolars/eunoia/commit/254adbd84888ecc8e6812782e4a0e7f26f012a6b))

### Dependencies
- updated eunoia to v1.6.0

## [1.5.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.4.0...eunoia-npm-v1.5.0) (2026-06-20)

### Dependencies
- updated eunoia to v1.5.0

## [1.4.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.3.0...eunoia-npm-v1.4.0) (2026-06-16)

### Dependencies
- updated eunoia to v1.4.0

## [1.3.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.2.0...eunoia-npm-v1.3.0) (2026-06-15)

### Dependencies
- updated eunoia to v1.3.0

## [1.2.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.1.0...eunoia-npm-v1.2.0) (2026-06-14)

### Features
- add self-contained browser bundle ([`770ad10`](https://github.com/jolars/eunoia/commit/770ad103072052ee87b7462ee93de351c4ad0998))

### Dependencies
- updated eunoia to v1.2.0

## [1.1.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v1.0.0...eunoia-npm-v1.1.0) (2026-06-12)

### Dependencies
- updated eunoia to v1.1.0

## [1.0.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.18.0...eunoia-npm-v1.0.0) (2026-06-12)

### Breaking changes
- replace default optimizer and add all variants ([`f0dcf77`](https://github.com/jolars/eunoia/commit/f0dcf77f8617bf4ffd41cd98f5b307d1cc42ff24))
- **ts:** drop support for raw wasm bindings ([`9022f22`](https://github.com/jolars/eunoia/commit/9022f22835380c667f8df6e72e637fe972d4d6f8))

### Features
- add `restarts` as option ([`2764dad`](https://github.com/jolars/eunoia/commit/2764dad04015525ac542002dbba4e3cfa459fe99))
- **ts:** thread set_anchor_regions through the wasm/ts path ([`cee98b8`](https://github.com/jolars/eunoia/commit/cee98b86acf3c1ae3e0585afe47d43adf2dd4f4b)), refs [#88](https://github.com/jolars/eunoia/issues/88)
- replace default optimizer and add all variants ([`f0dcf77`](https://github.com/jolars/eunoia/commit/f0dcf77f8617bf4ffd41cd98f5b307d1cc42ff24))
- **ts:** drop support for raw wasm bindings ([`9022f22`](https://github.com/jolars/eunoia/commit/9022f22835380c667f8df6e72e637fe972d4d6f8))

### Dependencies
- updated eunoia to v1.0.0

## [0.18.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.17.0...eunoia-npm-v0.18.0) (2026-06-03)

### Features
- **ts:** add headless @jolars/eunoia/svg serializer ([`d0fb43b`](https://github.com/jolars/eunoia/commit/d0fb43b99411fcbd321a083d93f6a6853ad143d1))

### Dependencies
- updated eunoia to v0.18.0

## [0.16.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.15.0...eunoia-npm-v0.16.0) (2026-05-28)

### Breaking changes
- **plotting:** replace curved leaders with edge-coupled leader strategy ([`848c739`](https://github.com/jolars/eunoia/commit/848c739bfdbba21280f43e9ae5a9b725dbff0a4b))

### Features
- **plotting:** add elbow labeling strategy ([`79881eb`](https://github.com/jolars/eunoia/commit/79881ebc1515fb9afae8891143aad69b683bbf82))
- **plotting:** replace curved leaders with edge-coupled leader strategy ([`848c739`](https://github.com/jolars/eunoia/commit/848c739bfdbba21280f43e9ae5a9b725dbff0a4b))
- **ts:** add venn interface for canonical venn diagrams ([`4bd1304`](https://github.com/jolars/eunoia/commit/4bd13048fa41f64318fb7d039312bdc217cb7f56))
- **plotting:** add curved leaders ([`33c160e`](https://github.com/jolars/eunoia/commit/33c160e7ed0f9fc6f016d413e67af9515bf83e30))

### Bug Fixes
- **ts:** set esModuleInterop to true ([`0de05d5`](https://github.com/jolars/eunoia/commit/0de05d533c85380612f05b3aaa125fc41cb3009f))
## [0.15.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.14.0...eunoia-npm-v0.15.0) (2026-05-12)

### Features
- **plotting:** expose `leader_gap` ([`33704a4`](https://github.com/jolars/eunoia/commit/33704a4787986aea46597235b25b9b126469d59f))
- **plotting:** expose `leader_end` ([`bcb11ce`](https://github.com/jolars/eunoia/commit/bcb11ce47ad91ef99bf1a0faf2321000968ffb68))
## [0.14.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.13.0...eunoia-npm-v0.14.0) (2026-05-11)

### Breaking changes
- remove strict placement API ([`33c1bf0`](https://github.com/jolars/eunoia/commit/33c1bf00397e728224a12ebf1d097b1a77cb0d46))

### Features
- remove strict placement API ([`33c1bf0`](https://github.com/jolars/eunoia/commit/33c1bf00397e728224a12ebf1d097b1a77cb0d46))
- add simple labeling api entrypoit ([`40ef7c7`](https://github.com/jolars/eunoia/commit/40ef7c7c1074522e38f2ec88da0e5afbab7fb10f))
- implement force-directed labeling strategy ([`988a3cf`](https://github.com/jolars/eunoia/commit/988a3cf95cb1c1a2128613dce5548da1c4e7eab1))
- add label placement strategies ([`e1a72ff`](https://github.com/jolars/eunoia/commit/e1a72ff1c35ee2bf9178caa075c7a6c39b9efcc8))
- rename `fit` to `euler` ([`8cd1e16`](https://github.com/jolars/eunoia/commit/8cd1e1663109f96320436dba2094d65d89ec01af))
## [0.13.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.12.0...eunoia-npm-v0.13.0) (2026-05-07)

### Features
- **plotting:** provide plotting details for complement ([`9568246`](https://github.com/jolars/eunoia/commit/9568246e9a86e164448588b40309b2ea9c061867)), closes [#56](https://github.com/jolars/eunoia/issues/56)
## [0.12.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.11.0...eunoia-npm-v0.12.0) (2026-05-06)

### Features
- support `complement` as a bounding box ([`9503454`](https://github.com/jolars/eunoia/commit/950345418eb3a862cf1bf2c055e67dec8d32d22b))
- support rectangles ([`5e3e1fb`](https://github.com/jolars/eunoia/commit/5e3e1fb99f0d6490bda268dfa30e02d6eeb48061))

## [0.11.0](https://github.com/jolars/eunoia/compare/eunoia-npm-v0.10.0...eunoia-npm-v0.11.0) (2026-05-06)

### Features
- add NPM package ([`ad1c3e7`](https://github.com/jolars/eunoia/commit/ad1c3e71cebdd25b310e10dd5dd53bac10d0a15d))
