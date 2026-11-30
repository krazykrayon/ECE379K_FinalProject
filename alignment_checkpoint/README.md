# Alignment checkpoint: presentation demo and learning reference

This folder is a standalone CPU learning project. It uses only the C++ standard
library and does not include, link, or read any other project files.

`main.cpp` runs three short demonstrations: translation, scaling plus translation,
and perspective. Each case prints four supplied point pairs, calculates a
homography, then applies it to the B points and compares the results with A.
There are no images, feature matching, or threads yet.

## Build and run

From this folder in a terminal with `g++` available:

```powershell
g++ -std=c++17 -Wall -Wextra -pedantic main.cpp -o point_demo.exe
.\point_demo.exe
```

If your terminal starts at the repository root, first run
`cd alignment_checkpoint`.

## What to show during the demo

1. **Given points:** each line identifies a B point and its matching A point.
2. **Calculated matrix:** the estimator receives only those point pairs.
3. **Check:** each mapped point is printed beside its expected A position and
   their distance in pixels. A fitting-pair RMSE below `1e-8` passes the demo.

Coordinates are displayed to three decimal places, matrices to six, and errors
in scientific notation. Calculations retain full `double` precision. The input
`50.0 / 3.0` preserves the perspective example more accurately than typing 16.667.

These are clean synthetic consistency checks on the SAME four pairs used for
fitting. They do not establish accuracy on unseen points or real photographs.
The reference walkthrough below retains the separate additional-point check.

Expected matrices (approximately):

```text
Translation          Scaling + translation     Perspective
1  0  40             1.5  0    10              1      0  40
0  1  20             0    0.5  20              0      1  20
0  0   1             0    0     1              0.001  0   1
```

To change the demo inputs, edit the three correspondence arrays in `main`.
`run_demo` handles the printing, estimation, and checks for each set.

## Preserved learning walkthrough

`reference_walkthrough.cpp` is a snapshot of the previous complete program,
including its original estimator and additional-point validation. It is a
separate executable, not linked into the presentation demo. The explanations
below refer to this reference file and its `main` function.

```powershell
g++ -std=c++17 -Wall -Wextra -pedantic reference_walkthrough.cpp -o reference_demo.exe
.\reference_demo.exe
```

Build each file separately; compiling both into one executable would define
`main` twice. Future implementation changes belong in `main.cpp`; the reference
is a historical learning snapshot.

The first part of the reference output:

```text
Point in B: (100, 80)
Mapped into A: (50, 70)
Expected for this example: (50, 70)

Synthetic correspondences (B -> A):
B (0, 0) -> A (40, 20)
B (200, 0) -> A (200, 16.6667)
B (200, 100) -> A (200, 100)
B (0, 100) -> A (40, 120)
```

## Read the code in this order

1. `Point` holds two pixel coordinates. Conventionally, image x increases to the
   right and y increases downward.
2. `Homography` stores three rows of three numbers. The matrix in `main` maps
   coordinates from image B into image A.
3. `transform_point` calculates three intermediate numbers:

   ```text
   X = h[0][0] * x + h[0][1] * y + h[0][2]
   Y = h[1][0] * x + h[1][1] * y + h[1][2]
   W = h[2][0] * x + h[2][1] * y + h[2][2]
   output = (X / W, Y / W)
   ```

   The extra input coordinate 1 allows translation to be expressed by matrix
   multiplication. Dividing by W is what lets this same function also express
   perspective effects when W varies with position.
4. For our matrix, X = x - 50, Y = y - 10, and W = 1. Thus (100, 80)
   becomes (50, 70). This example is a translation, a simple kind of homography.

The near-zero check prevents division by zero or a tiny value in these controlled
examples. It is not a complete validator for arbitrary matrices.

## Small experiments for step 1

Predict each result before editing and running. Change one thing at a time and
update the printed expected result to match your experiment.

- Change the translations from -50 and -10 to 0 and 0. The point should stay put.
- Starting from that identity matrix, change the first two diagonal entries from
  1 to 2. The output should be (200, 160): scaling about the coordinate origin.
- Starting from identity again, change the bottom-left entry to 0.001. Now
  W = 1.1 for this point, giving approximately (90.9091, 72.7273).

These experiments change `h_b_to_a`, the first matrix in `main`. The separate
`known_h` matrix belongs to step 2.

## Step 2: synthetic correspondences

A `Correspondence` stores a point in B and its matching point in A. In a real
pipeline, the feature matcher would supply these coordinates. Here we manufacture
correct pairs ourselves, so we can work independently of feature detection.

`make_correspondences` loops over four supplied points in B, copies each one into
a pair, and uses `transform_point` to calculate its partner in A. It returns an
array containing all four pairs. In `main`, `auto` lets the compiler infer that
returned array type; it is still a fixed C++ type.

The four input points form a rectangle. These represent chosen feature positions,
not necessarily the boundaries of an image. Their partners form a quadrilateral.
For this example, the hand-chosen matrix gives:

```text
x_A = (x_B + 40) / (0.001*x_B + 1)
y_A = (y_B + 20) / (0.001*x_B + 1)
```

For B = (200, 100), the denominator is 1.2, so A = (240/1.2, 120/1.2)
= (200, 100). For points with x = 0, the denominator is 1. The different
denominators make this more than a simple translation.

Try changing the bottom-left entry of `known_h` from 0.001 to 0. All pairs should
then describe the same translation: 40 pixels right and 20 pixels down.

This step generates inputs. Step 3 gives only those pairs to the estimator and
keeps `known_h` separately for checking the answer.

## Step 3: recover the matrix from the pairs

Read `estimate_homography` first, then `solve_equations`, then the new section at
the end of `main`. Everything still runs on the CPU and uses only this folder.

### Turn the pairs into equations

Write the unknown matrix as:

```text
[a b c]
[d e f]
[g h 1]
```

For a point (x, y) in B matching (u, v) in A, we know x, y, u, and v.
We want to find a through h. The x-coordinate mapping says:

```text
u = (a*x + b*y + c) / (g*x + h*y + 1)
u*(g*x + h*y + 1) = a*x + b*y + c
a*x + b*y + c - g*u*x - h*u*y = u
```

The y-coordinate mapping gives a second equation:

```text
d*x + e*y + f - g*v*x - h*v*y = v
```

Because the point coordinates are known, these are linear equations in the
eight unknown matrix entries. Four pairs give eight equations. Each stored row
has eight coefficients, in the order a,b,c,d,e,f,g,h, followed by the value on
the right-hand side. This is why `EquationSystem` has 8 rows and 9 columns;
it is an equation table, not an image transformation matrix.

### Solve the equations

`solve_equations` uses Gauss-Jordan elimination with partial pivoting:

1. Select a row with a large coefficient for the current unknown and swap it
   into position. This avoids an unnecessary zero or small divisor.
2. Divide that row by the coefficient, making it 1.
3. Subtract multiples of that row from all other rows, removing that unknown
   from those rows.
4. Repeat for all eight unknowns. The rightmost column then contains the answer.

These are the same algebraic operations used to solve simultaneous equations by
hand. For example, subtracting `2*a + b = 5` from `3*a + b = 7` gives `a = 2`.
The loop performs this elimination systematically across eight equations.

### Check predictions

`main` prints the estimated matrix. It should be approximately:

```text
1      0  40
0      1  20
0.001  0   1
```

Tiny values such as `1e-16` instead of zero are normal floating-point rounding.
The program also compares both matrices on three additional points that were
not used for fitting. The error is the distance between their output positions,
in pixels. RMSE means square each distance, average, then take the square root.
For this clean synthetic example, errors should be close to zero; an RMSE above
`1e-8` makes the program exit with a failure code. This threshold is for this
controlled example, not a realistic requirement for measured image features.

Try changing the translation, scaling, or mild perspective in `known_h` and
rebuilding. The estimator should recover the new mapping without any changes
to the estimation function. It receives only `matches`.

### Current limits

- Exactly four correct pairs, with well-spread, nondegenerate geometry.
- Fixing the bottom-right entry to 1 assumes that entry can be nonzero for the
  desired homography. This does not represent every possible homography.
- No point normalization, noisy-data fitting, outlier rejection, or complete
  input validation. The absolute pivot threshold is a simple demo safeguard.
- Synthetic recovery checks the algebra; it does not establish real-photo
  alignment quality. Image warping is the next separate step.
