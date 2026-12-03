-- Fluid and rock-fluid tables for the Day 14 row (included by the two decks).
-- Day 14 has ONE slightly compressible fluid with B = 1 and mu = 1 cp. kusim is an oil-water
-- simulator, so the single fluid is mimicked: oil and water get the same viscosity (1 cp), the
-- same Bo = Bw = 1, no fluid compressibility, and straight-line relative permeabilities
-- (krw = Sw, kro = 1 - Sw, no capillary pressure). The total mobility is then k/mu whatever the
-- saturation, so the pressure behaves like the single-phase row of Day 13 and Day 14.
-- The compressibility of Day 14 (ct = 1e-5 1/psi) is all rock compressibility (ROCK in the deck).
PVDO
-- pressure   Bo   viscosity
   1000      1.0   1.0
   5000      1.0   1.0 /
PVTW
-- p ref  Bw   Cw   viscosity  viscosibility
   3000  1.0   0    1.0        0 /
SWOF
-- Sw   krw  kro  Pcow (psi)
   0.0  0.0  1.0  0.0
   1.0  1.0  0.0  0.0 /
