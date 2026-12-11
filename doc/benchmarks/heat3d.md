# Heat 3D Benchmark Report

This report outlines the techniques used to optimize the heat equation in 3D space and compares performance gains from each. The second part of the report discusses how some of these optimizations were automated using the swiftpack decorator.

## Introduction to Heat Equation
The heat equation is a partial differential equation that describes how thermal energy spreads through a given material over time. The partial differential equation becomes a stencil problem. Array elements are updated according to a fixed pattern called a stencil. 
<p align="center">
<img src="heat3d_images/image-2.png" alt="alt text" width="20%">
</p>
<p align="center">
<img src="heat3d_images/image.png" alt="alt text" width="50%">
</p>
For each stencil operation 7 values must be read from memory, 1 written to memory and 13 floating point operations must be performed. 
Assuming 64bit values.
**Flops Per Byte = 13 / (8 * 8) = 0.203** 
Making this operation heavily limited by memory bandwidth on most systems.
For this reason the size of the array being tested and if it could fit into the CPU cache had a large effect on peformance. 3D arrays that were cubic in shape where each dimension was 64, 128 and 256 elements long were tested. The size of the arrays respectivley in is 2.1MB, 16.8MB and 134.2MB. The computer used for benchmarking had a AMD Ryzen 3600 processor with the following caches L1 384kB, L2 3MB and L3 32MB. There are only 2 L3 cahces shared across 3 cores each. The impact of array size was very significant as expected.

## 0 - Niave Baseline
The niave implementation based on polybench
```python
def solve_heat_naive_python_0(T, steps, r):
    nx, ny, nz = T.shape
    
    # Create working buffers
    T_curr = T.copy()
    T_next = np.zeros((nx, ny, nz), dtype=T.dtype)

    for step in range(steps//2):
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    T_next[i, j, k] =  r * (T_curr[i+1, j, k] - 2.0 * T_curr[i, j, k] + T_curr[i-1, j, k]
                                         + T_curr[i, j+1, k]  - 2.0 * T_curr[i, j, k] + T_curr[i, j-1, k]
                                         + T_curr[i, j, k+1]  - 2.0 * T_curr[i, j, k] + T_curr[i, j, k-1]) 
                                         + T_curr[i, j, k];


        # Swap buffers for next time step
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    T_curr[i, j, k] =  r * (T_next[i+1, j, k] - 2.0 * T_next[i, j, k] + T_next[i-1, j, k]
                                         + T_next[i, j+1, k]  - 2.0 * T_next[i, j, k] + T_next[i, j-1, k]
                                         + T_next[i, j, k+1]  - 2.0 * T_next[i, j, k] + T_next[i, j, k-1]) 
                                         + T_next[i, j, k];

    
    if steps % 2 == 1:
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    T_next[i, j, k] =  r * (T_curr[i+1, j, k] - 2.0 * T_curr[i, j, k] + T_curr[i-1, j, k]
                                        + T_curr[i, j+1, k]  - 2.0 * T_curr[i, j, k] + T_curr[i, j-1, k]
                                        + T_curr[i, j, k+1]  - 2.0 * T_curr[i, j, k] + T_curr[i, j, k-1]) 
                                        + T_curr[i, j, k];
        return T_next

    return T_curr
```
While this seems verbose each set of ijk loops is identical in logic and can be replaced with an inline function to keep the code more concise. The reason for multiple sets of spatial loops is that it avoids moving memory without also operating on it at the same time. Since stencil operations require the whole buffer be updated at the end of each time step it requires two buffers per pass one for reading and one for writing.

Multiplying by the thermal constant **r** at each also helps maximize the number of operations per read.

## 1 - Numba Optimized
The first major improvement is to move the inner computation into Numba JIT code:
```python
@njit
def solve_heat_numba_1(T, steps, r):
```
Algorithm remains the same but very large performance boost.

## 2 - Reduced operations
The number of operations could be reduced at each element by acumulating more before subtracting the current element value all together times 6 instead 3 seperate times for x, y and z direction:
```python
@njit
 for step in range(steps//2):
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    T_next[i, j, k] =  r * (T_curr[i+1, j, k] + T_curr[i-1, j, k]
                                         + T_curr[i, j+1, k]  + T_curr[i, j-1, k]
                                         + T_curr[i, j, k+1]  + T_curr[i, j, k-1] - 6.0 * T_curr[i, j, k]) + T_curr[i, j, k];
```
While this brings down the total FLOPs from 13 to 9 per iteration it results in very little performance gain since the operation is memory bandwidth limited not compute bound. It will however reduce the precision by several bits due to mantissa movement from greater accumulation described by 
bits_lost = log2(Sum/Diff) + 3
For this change was not carried forward into further optimizations.

## 3 - Fast Math
Using the fastmath flag on the just in time compiler also did not yeild significant gains due to memory bound nature. The fastmath flag can reduce precision due to reordering of operations like what was done manually in the reduced operations step. Due to the potential loss of precision with no significant speed up change the use of this flag was not carried forward.

## 4 - Copy Buffer
This case is to measure the cost of swapping the read and write buffers on each pass through the array. Not an optimization but for reference purposes.

## 5 - Scalar Replacement
Use scalar replacement to keep reused array reads in cache:
```python
@njit(inline="always", fastmath=False)
def step_cache(T_in, T_out, r):
    nx, ny, nz = T_in.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            k_prev = T_in[i, j, 0]
            k_curr = T_in[i, j, 1]
            
            for k in range(1, nz - 1):
                k_next = T_in[i, j, k + 1]
                T_out[i, j, k] =  r * (T_in[i+1, j, k] - 2.0 * k_curr + T_in[i-1, j, k]
                                     + T_in[i, j+1, k]  - 2.0 * k_curr + T_in[i, j-1, k]
                                     + k_next  - 2.0 * k_curr + k_prev) + k_curr;
                k_prev = k_curr
                k_curr = k_next
```
The next k indexed value becomes the new center and the old center becomes the previous value. The center value [i,j,k] is also used many places in equation so reading it once makes sense. Since there is low spatial reuse in this operation, it will be many loop cycles until we reuse values along the i and j axis the effects of moving indexes into cached scalars quickly hits a wall. Small but consistent gains were made by doing this.

## 6 - Loop Unrolling
Next unrolling the innermost k loop to perform steps of two was done:
```python
def step_unroll(T_in, T_out, r):
    nx, ny, nz = T_in.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):  
            k_prev = T_in[i, j, 0] 
            k_curr = T_in[i, j, 1]      
            for k in range(1, nz - 1, 2):
                k_next = T_in[i, j, k + 1]
                k_next_next = T_in[i, j, k + 2]

                T_out[i, j, k] =  r * (T_in[i+1, j, k] - 2.0 * k_curr + T_in[i-1, j, k]
                                     + T_in[i, j+1, k]  - 2.0 * k_curr + T_in[i, j-1, k]
                                     + k_next  - 2.0 * k_curr + k_prev) + k_curr

                T_out[i, j, k+1] =  r * (T_in[i+1, j, k+1] - 2.0 * k_next + T_in[i-1, j, k+1]
                                      + T_in[i, j+1, k+1]  - 2.0 * k_next + T_in[i, j-1, k+1]
                                      + k_next_next  - 2.0 * k_next + k_curr) + k_next

                k_curr = k_next_next 
                k_prev = k_next
```
This drastically reduced performance, almost cutting it in half. Using the Godbolt Numba compiler it can be seen that in the original implmentation, outside the innermost k loop the six base pointers are loaded into registers. These pointers are then just incremented in registers as loop increments.  
However in the unrolled implementation by using k+1 and k+2 multiple derived index expressions tited to non unit step cause numbas range bounds to fail, resulting it adding extra range bound check operations. This also means the address being indexed is no longer a simple function of loop counter so instead of just incrementing a pointer each cycle more complex conditional logic must be added and offsets commputed from scratch each time

Original innermost loop assmebly block
```asm
.LBB0_22:
        vmovapd %xmm0, %xmm2
        vmovsd  16(%r9,%r15,8), %xmm0
        vmovsd  8(%r11,%r15,8), %xmm3
        vaddsd  %xmm2, %xmm2, %xmm4
        vsubsd  %xmm4, %xmm3, %xmm3
        vaddsd  8(%r8,%r15,8), %xmm3, %xmm3
        vaddsd  8(%rax,%r15,8), %xmm3, %xmm3
        vsubsd  %xmm4, %xmm3, %xmm3
        vaddsd  8(%rdx,%r15,8), %xmm3, %xmm3
        vaddsd  %xmm3, %xmm0, %xmm3
        vsubsd  %xmm4, %xmm3, %xmm3
        vaddsd  %xmm3, %xmm1, %xmm1
        vmulsd  %xmm5, %xmm1, %xmm1
        vaddsd  %xmm1, %xmm2, %xmm1
        vmovsd  %xmm1, 8(%rdi,%r15,8)
        incq    %r15
        vmovapd %xmm2, %xmm1
        cmpq    %r15, %rcx
        jne     .LBB0_22
```
Unrolled innermost loop assembly block
```asm
.LBB0_22:
        leaq    1(%r9), %r11
        cmpq    $-1, %r11
        movl    $0, %ecx
        cmovlq  %rsi, %rcx
        leaq    (%r10,%rcx), %r14
        addq    %r9, %r14
        cmpq    $-2, %r11
        movl    $0, %eax
        cmovlq  %rsi, %rax
        sarq    $63, %r11
        andq    %rsi, %r11
        leaq    (%r15,%r11), %r8
        addq    %r9, %r8
        vmovsd  8(%rbx,%r8,8), %xmm2
        vaddsd  %xmm0, %xmm0, %xmm4
        vsubsd  %xmm4, %xmm2, %xmm2
        leaq    (%r12,%r11), %rsi
        addq    %r9, %rsi
        vaddsd  8(%rbx,%rsi,8), %xmm2, %xmm2
        leaq    (%r11,%rbp), %rsi
        addq    %r9, %rsi
        vaddsd  8(%rbx,%rsi,8), %xmm2, %xmm2
        vsubsd  %xmm4, %xmm2, %xmm2
        leaq    (%rdx,%r11), %rsi
        addq    %r9, %rsi
        vaddsd  8(%rbx,%rsi,8), %xmm2, %xmm5
        movq    280(%rsp), %rsi
        vmovsd  16(%rbx,%r14,8), %xmm2
        addq    %r10, %rax
        addq    %r9, %rax
        vmovsd  24(%rbx,%rax,8), %xmm3
        vaddsd  %xmm5, %xmm2, %xmm5
        vsubsd  %xmm4, %xmm5, %xmm4
        vaddsd  %xmm4, %xmm1, %xmm1
        vmulsd  %xmm6, %xmm1, %xmm1
        vaddsd  %xmm1, %xmm0, %xmm1
        addq    %r10, %r11
        addq    %r9, %r11
        vmovsd  %xmm1, 8(%r13,%r11,8)
        leaq    (%r15,%rcx), %rax
        addq    %r9, %rax
        vmovsd  16(%rbx,%rax,8), %xmm1
        vaddsd  %xmm2, %xmm2, %xmm4
        vsubsd  %xmm4, %xmm1, %xmm1
        leaq    (%r12,%rcx), %rax
        addq    %r9, %rax
        vaddsd  16(%rbx,%rax,8), %xmm1, %xmm1
        leaq    (%rcx,%rbp), %rax
        addq    %r9, %rax
        vaddsd  16(%rbx,%rax,8), %xmm1, %xmm1
        vsubsd  %xmm4, %xmm1, %xmm1
        addq    %rdx, %rcx
        addq    %r9, %rcx
        vaddsd  16(%rbx,%rcx,8), %xmm1, %xmm1
        vaddsd  %xmm1, %xmm3, %xmm1
        vsubsd  %xmm4, %xmm1, %xmm1
        vaddsd  %xmm1, %xmm0, %xmm0
        vmulsd  %xmm6, %xmm0, %xmm0
        vaddsd  %xmm0, %xmm2, %xmm0
        vmovsd  %xmm0, 16(%r13,%r14,8)
        decq    %rdi
        addq    $2, %r9
        vmovapd %xmm3, %xmm0
        vmovapd %xmm2, %xmm1
        cmpq    $1, %rdi
        jg      .LBB0_22
```

## 7 thru 19 - Tiling
Since this program is heavily memory bandwidth limited there was a lot of motivation to improve performance through tiling and making most of cache storage. 1D, 2D and 3D tiling were all applied in steps of 16, 32 and 64.

Overall 1D tiling worked the best on the outermost loop i at a step size of 32 or 64.
```python
@njit(inline="always", fastmath=False)
def step_tiled_i(T_in, T_out, r, tile=64):
    nx, ny, nz = T_in.shape
    
    for i0 in range(1, nx - 1, tile):
        i1 = min(i0 + tile, nx - 1)

        for i in range(i0, i1):
            for j in range(1, ny - 1):
                k_prev = T_in[i, j, 0]
                k_curr = T_in[i, j, 1]
            
                for k in range(1, nz -  1):
                    k_next = T_in[i, j, k + 1]
                    T_out[i, j, k] = r * (
                        T_in[i + 1, j, k] - 2.0 * k_curr + T_in[i - 1, j, k]
                        + T_in[i, j + 1, k] - 2.0 * k_curr + T_in[i, j - 1, k]
                        + k_next - 2.0 * k_curr + k_prev
                    ) + k_curr
                    
                    k_prev = k_curr
                    k_curr = k_next
```
Performance gains from tiling were not as significant as hoped for. One large reason for this is the low spatial reuse in the 3D Heat Equation. The overhead the tiling logic adds and the fact that based on performance plots on the roofline model the program was making some good use of the caches to store data even on large arrays already before tiling was added. The 1D tiling has the lowest logic overhead and tiling innermost loop k resulted in breaking up memory fetching operations which greatly reduced peformance. 1D and 2D tilling resulted in very similair performance differences which can be explained by increase in logic overhead with just 1D performing the best.

## 20 & 21 - Loop Exchange
The loop order of ijk was already the optimum based on the way the 3d matrix was constructed.
```python
T_init = np.zeros((Nx, Ny, Nz), data_type)
```
By default NumPy stores arrays in C-contiguous (row-major) order.
Z indexes will be located next to each other in memory and X indexes will be farthest apart.
So optimum loop order is for z to be innermost loop and x to be outer most. 
This was demonstrated by how moving z (k) indexing to an outer loop drastically dropped performance.
Furthermore swapping y to the outermost loop and x to the middle decreased performance.

## 22 thru 24 - Parallel
Making the spatial i, j and k loops parallel increased performance a great deal when the operation was performed on arrays small enough to fit into caches. On much larger arrays the perofrmance gain was negliable. Making inner loops j and k offered relativly little performance gains over just making i parallel which is not suprising given increased overhead for reducing returns as units of work made parallel become smaller.

## 25 Parallel Tiling
Combining parallelization of outer loop i and tiling was benchmarked and did not show any promise peforming both worse then just tiling or paralization. This makes sense since breaking up the amount of work being made parallel into small pieces reduces the return for added overhead and tilling did not provide significant gains to performance.

## 26 Vectorized
Tried using NumPy universal functions on array slices to see if it would improve performance 
by potentially allowing greater vectorization:
```python
@njit
def solve_heat_numba_vectorized_11(T, steps, r):
    nx, ny, nz = T.shape
    
    # Create working buffers
    T_curr = T.copy()
    T_next = np.zeros((nx, ny, nz), dtype=T.dtype)

    for step in range(steps // 2):
        
        C = T_curr[1:-1, 1:-1, 1:-1]
        neighbors = (
            T_curr[2:,   1:-1, 1:-1] + T_curr[:-2,  1:-1, 1:-1] +  # X neighbors
            T_curr[1:-1, 2:,   1:-1] + T_curr[1:-1, :-2,  1:-1] +  # Y neighbors
            T_curr[1:-1, 1:-1, 2:  ] + T_curr[1:-1, 1:-1, :-2]     # Z neighbors
        )
        T_next[1:-1, 1:-1, 1:-1] = r * (neighbors - 6.0 * C) + C

        C_next = T_next[1:-1, 1:-1, 1:-1]
        neighbors_next = (
            T_next[2:,   1:-1, 1:-1] + T_next[:-2,  1:-1, 1:-1] +  # X neighbors
            T_next[1:-1, 2:,   1:-1] + T_next[1:-1, :-2,  1:-1] +  # Y neighbors
            T_next[1:-1, 1:-1, 2:  ] + T_next[1:-1, 1:-1, :-2]     # Z neighbors
        )
        T_curr[1:-1, 1:-1, 1:-1] = r * (neighbors_next - 6.0 * C_next) + C_next

    if (steps % 2):
        C = T_curr[1:-1, 1:-1, 1:-1]
        neighbors = (
            T_curr[2:,   1:-1, 1:-1] + T_curr[:-2,  1:-1, 1:-1] +  # X neighbors
            T_curr[1:-1, 2:,   1:-1] + T_curr[1:-1, :-2,  1:-1] +  # Y neighbors
            T_curr[1:-1, 1:-1, 2:  ] + T_curr[1:-1, 1:-1, :-2]     # Z neighbors
        )
        T_next[1:-1, 1:-1, 1:-1] = r * (neighbors - 6.0 * C) + C
        return T_next

    return T_curr
```
This code pefromed poorly compared to numba niave case. The use of universal numpy functions on whole array slices is fast in terms of the fact that is is does using compiled C loops but slow because each operation done this what executes on its on as a seperate pass over memory and allocates a temporary output array for each intermediate step. Since this is already such a memory bandwidth limited operation it is easy to see why this would wipe out peformance.

## 27 Temporal Tiling
There is a technique known as temporal tiling where multiple time steps are calculated on a smaller section of total array. In theory this makes it easier to store data in cache but has the following issues.
- Large logic overhead
- Each section requires a “halo” or buffer area around it since stencil calculations rely on neighbors resulting in duplicated calculations.
- Results in areas of inaccuracy around edges of chunks.
- More time steps done per chunk results in need for larger halo and larger calculation inaccuracies due to chunk borders.

Temporal tiling of two steps in time was done and resulted in worse peformance than niave numba case.
I did not explore this optimization more deeply after even simplest implementation resulted in poor results in both execution speed and precision.

## 29 - Numba Stencil Kernel
Numba does have a built in stencil decorator:
```python
@stencil
def heat_kernel(arr, r):
    return r * (
        arr[1, 0, 0] - 2.0 * arr[0, 0, 0] + arr[-1, 0, 0] + 
        arr[0, 1, 0] - 2.0 * arr[0, 0, 0] + arr[0, -1, 0] +  
        arr[0, 0, 1] - 2.0 * arr[0, 0, 0] + arr[0, 0, -1]    
    ) + arr[0, 0, 0]

@njit(parallel=True, fastmath=False)
def solve_heat_numba_stencil(T, steps, r):
    nx, ny, nz = T.shape
    
    # Create working buffers
    T_curr = T.copy()
    T_next = np.zeros((nx, ny, nz), dtype=T.dtype)

    for step in range(steps // 2):
        # Apply stencil with pre-allocated output buffers using 'out='
        heat_kernel(T_curr, r, out=T_next)
        heat_kernel(T_next, r, out=T_curr)

    if (steps % 2):
        heat_kernel(T_curr, r, out=T_next)
        return T_next

    return T_curr
```
Implementation is very straight forward and performance is was generally very close to niave numba implementation.

## 30 - SciPy Laplacian
SciPy implements a laplacian function as part of ndimage that can be used to implement the Heat Equation in 3D. It slower than the Numba Niave implementation for a few reasons. The first being that multiplication by the thermal coefficant must be done as a seperate dot product operation at the end of each step. The other being that this implementation runs a generic laplace over each axis and accumulates the result at the end resulting in 3 seperate passes through memory. The Scipay implementation also supports more complex boundary condition padding options such as mirror, reflect, wrap or be constant at the boundaries. Unfortunaley Sci Py does not implement a laplacian that works across a 3D array in one pass.
```python
def solve_heat_scipy(T, steps, r):
    T_curr = T.copy()
    d2T = np.empty_like(T_curr)

    for _ in range(steps):
        d2T = laplace(T_curr, output=d2T, mode='constant', cval=0.0)
        T_curr += np.dot(r, d2T)
        
    return T_curr
```
## 31 - Py PDE
Py PDE is a general partial differential equation solver for python. I wanted to see if it would return better results than the Sci Py ndimage Laplacian implementation. The peformance was about twice as good as the Sci Py implementation on large arrays but still much slower than niave numba.
Unlike the Sci Py implementation it performs all the operations in 1 fused pass like the custom niave implmentation reducing memory overhead. However, it also has native python wrappers and boundary condition logic that run after each time step slowing it down. This explains why it was the only implementation that appeared to increase in computational performance as the grid got larger since the native python wrapper logic became less significant as the amount of computation performed by heat 3D kernel grew.

```python
class ExplicitHeat3D(PDEBase):
    def __init__(self, r, bc={"value": 0.0}):
        super().__init__()
        self.r = r
        self.bc = bc

    def evolution_rate(self, state, t=0):
        return self.r * state.laplace(bc=self.bc)

def solve_heat_pypde(T_init, steps, r):
    nx, ny, nz = T_init.shape
    
    # 1. Define 3D Cartesian grid with unit spacing (dx = dy = dz = 1.0)
    grid = CartesianGrid([[0, nx], [0, ny], [0, nz]], [nx, ny, nz], periodic=False)
    state = ScalarField(grid, data=T_init.copy())
    
    # 2. Initialize PDE with Dirichlet boundary condition (T = 0)
    eq = ExplicitHeat3D(r=r, bc={"value": 0.0})
    
    # 3. Use solver="euler" for fixed time-step Forward Euler (dt = 1.0)
    # Also disable the progress bar (tracker=None) so it doesn't slow down benchmarks
    result = eq.solve(
        state, 
        t_range=steps, 
        dt=1.0, 
        solver="euler", 
        tracker=None
    )
    
    return result.data
```

## GPU Implementation
I was curious how much of a performance boost I could acheive running Heat 3D on a GPU after hitting challenges due to the memory bound nature of the operation when running on the CPU. I created a small demo using the taichi python library since it supported AMD graphics cards which was what was avaiable for testing.

```python
@ti.kernel
def heat_step(curr: ti.template(), next_gen: ti.template(), r: ti.f64):
    # Using ti.template() allows passing fields dynamically into the kernel
    for i, j, k in ti.ndrange((1, N - 1), (1, N - 1), (1, N - 1)):
        next_gen[i, j, k] = r * (
            curr[i+1, j, k] - 2.0 * curr[i, j, k] + curr[i-1, j, k] +
            curr[i, j+1, k] - 2.0 * curr[i, j, k] + curr[i, j-1, k] +
            curr[i, j, k+1] - 2.0 * curr[i, j, k] + curr[i, j, k-1]
        ) + curr[i, j, k]

def solve_heat_taichi(T_host, steps, r):
    # Load initial host data into field_a
    field_a.from_numpy(np.ascontiguousarray(T_host, dtype=np.float64))
    field_b.from_numpy(np.ascontiguousarray(T_host, dtype=np.float64))
    
    curr = field_a
    next_gen = field_b
    
    for step in range(steps):
        heat_step(curr, next_gen, r)
        curr, next_gen = next_gen, curr
        
    return curr.to_numpy()
```
This implementation reached 52.36 GFLOP/s on a 256x256x256 array, while the best achieved in the other benchmarks running on the CPU was 12.11 GFLOP/s a 4.32 times speedup. The computer it ran on had a AMD RX 6600 with peak memory bandwidth calculated to be 224GB/s while the computers CPU RAM bandwidth was calculated at 51GB/s. Meaning the 4.32 times speed up could largely be explained by the GPUs 4.39 times greater memory bandwith. This is intresting because much greater speeds were acheived on the GPU not primarily due to its massively parallel capabilites but because the memory bandwidth was so much higher and appears to still be the limiting factor in performance gains.

CPU Memory Bandwidth: DDR4 3200 
3200 * 64 * 2 / 8 = 51.2GB/s

GPU Memory Bandwidth: AMD Radeon RX6600 (GDDR6)
1750M * 128 * 8 / 8 = 224GB/s

## Summary

The overall progression can be summarized as:
- Correct but slow python implementation
- JIT compilation to remove interpreter overhead
- Determining fastmath optimization flag performance boost not worth precision trade off
- Caching reused array indexs in core loop using scalar replacement
- Measuring loop unrolling to see if gains could be realized
- Attempting to improve performace via tiling with no significant success
- Confirming loops were in ideal order for memory access 
- Parallel outer loops using prange
- Investigating temporal tiling which proved to not improve performance and greatly reduce precision in this case.

Benchmarch Output on 256x256x256 Cube:


| Baseline Implementation | GFLOP/s | Time (s) | Abs Speedup | Rel Speedup | Correct |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 0_python_naive | 0.006 | 3886.872 | 1.00x | 1.00x | PASS |
| 1_numba_naive | 15.076 | 1.447 | 2686.70x | 2686.70x | PASS |
| 2_numba_reduced_op | 21.308 | 1.024 | 3797.40x | 1.41x | PASS |
| 3_numba_fast_math | 18.084 | 1.206 | 3222.85x | 0.85x | PASS |
| 4_copy_buffer | 7.245 | 3.010 | 1291.17x | 0.40x | PASS |
| 5_numba_cached | 13.847 | 1.575 | 2467.71x | 1.91x | PASS |
| 6_unrolled | 4.663 | 4.677 | 830.99x | 0.34x | PASS |
| 7_numba_tiling_i16 | 13.901 | 1.569 | 2477.39x | 2.98x | PASS |
| 8_numba_tiling_i32 | 13.857 | 1.574 | 2469.48x | 1.00x | PASS |
| 9_numba_tiling_i64 | 13.879 | 1.571 | 2473.45x | 1.00x | PASS |
| 10_numba_tiling_j16 | 13.589 | 1.605 | 2421.79x | 0.98x | PASS |
| 11_numba_tiling_j32 | 13.342 | 1.635 | 2377.68x | 0.98x | PASS |
| 12_numba_tiling_j64 | 13.487 | 1.617 | 2403.56x | 1.01x | PASS |
| 13_numba_tiling_ij16 | 13.282 | 1.642 | 2366.94x | 0.98x | PASS |
| 14_numba_tiling_ij32 | 13.207 | 1.651 | 2353.61x | 0.99x | PASS |
| 15_numba_tiling_ij64 | 13.454 | 1.621 | 2397.65x | 1.02x | PASS |
| 16_numba_tiling_ijk32 | 3.008 | 7.252 | 535.98x | 0.22x | PASS |
| 17_numba_tiling_ij16k32 | 3.056 | 7.137 | 544.60x | 1.02x | PASS |
| 18_numba_tiling_ij16k64 | 3.834 | 5.689 | 683.24x | 1.25x | PASS |
| 19_numba_tiling_ij8k32 | 3.286 | 6.637 | 585.64x | 0.86x | PASS |
| 20_loop_change_jki | 0.693 | 31.495 | 123.41x | 0.21x | PASS |
| 21_loop_change_kji | 0.483 | 45.170 | 86.05x | 0.70x | PASS |
| 22_numba_parallel | 25.299 | 0.862 | 4508.53x | 52.39x | PASS |
| 23_numba_parallel | 25.229 | 0.864 | 4496.19x | 1.00x | PASS |
| 24_numba_parallel | 25.389 | 0.859 | 4524.54x | 1.01x | PASS |
| 25_parallel_tiling | 2.949 | 7.395 | 525.61x | 0.12x | PASS |
| 26_vectorized | 0.813 | 26.828 | 144.88x | 0.28x | PASS |
| 27_temporal_tiling_2_steps | 4.473 | 4.876 | 797.09x | 5.50x | FAIL |
| 29_stencil_kernel | 16.435 | 1.327 | 2928.84x | 3.67x | PASS |
| 30_sci_py_laplacian | 0.417 | 52.311 | 74.30x | 0.03x | PASS |
| 31_pypde | 1.020 | 21.389 | 181.72x | 2.45x | PASS |

![alt text](heat3d_images/image-3.png)


Benchmarch Output on 64x64x64 Cube:

| Baseline Implementation | GFLOP/s | Time (s) | Abs Speedup | Rel Speedup | Correct |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 0_python_naive | 0.006 | 481.340 | 1.00x | 1.00x | PASS |
| 1_numba_naive | 14.919 | 0.183 | 2634.10x | 2634.10x | PASS |
| 2_numba_reduced_op | 22.998 | 0.119 | 4060.41x | 1.54x | PASS |
| 3_numba_fast_math | 18.095 | 0.151 | 3194.74x | 0.79x | PASS |
| 4_copy_buffer | 6.968 | 0.391 | 1230.17x | 0.39x | PASS |
| 5_numba_cached | 13.992 | 0.195 | 2470.35x | 2.01x | PASS |
| 6_unrolled | 4.784 | 0.570 | 844.58x | 0.34x | PASS |
| 7_numba_tiling_i16 | 13.901 | 0.196 | 2454.25x | 2.91x | PASS |
| 8_numba_tiling_i32 | 14.059 | 0.194 | 2482.17x | 1.01x | PASS |
| 9_numba_tiling_i64 | 14.029 | 0.194 | 2476.87x | 1.00x | PASS |
| 10_numba_tiling_j16 | 13.643 | 0.200 | 2408.68x | 0.97x | PASS |
| 11_numba_tiling_j32 | 13.762 | 0.198 | 2429.80x | 1.01x | PASS |
| 12_numba_tiling_j64 | 13.788 | 0.198 | 2434.30x | 1.00x | PASS |
| 13_numba_tiling_ij16 | 13.587 | 0.201 | 2398.82x | 0.99x | PASS |
| 14_numba_tiling_ij32 | 13.547 | 0.201 | 2391.74x | 1.00x | PASS |
| 15_numba_tiling_ij64 | 13.495 | 0.202 | 2382.68x | 1.00x | PASS |
| 16_numba_tiling_ijk32 | 4.016 | 0.679 | 709.03x | 0.30x | PASS |
| 17_numba_tiling_ij16k32 | 4.158 | 0.656 | 734.09x | 1.04x | PASS |
| 18_numba_tiling_ij16k64 | 4.793 | 0.569 | 846.18x | 1.15x | PASS |
| 19_numba_tiling_ij8k32 | 4.105 | 0.664 | 724.77x | 0.86x | PASS |
| 20_loop_change_jki | 0.210 | 12.953 | 37.16x | 0.05x | PASS |
| 21_loop_change_kji | 0.282 | 9.654 | 49.86x | 1.34x | PASS |
| 22_numba_parallel | 67.437 | 0.040 | 11906.34x | 238.79x | PASS |
| 23_numba_parallel | 67.711 | 0.040 | 11954.72x | 1.00x | PASS |
| 24_numba_parallel | 81.351 | 0.034 | 14362.87x | 1.20x | PASS |
| 25_parallel_tiling | 3.119 | 0.874 | 550.65x | 0.04x | PASS |
| 26_vectorized | 0.824 | 3.309 | 145.47x | 0.26x | PASS |
| 27_temporal_tiling_2_steps | 5.839 | 0.467 | 1030.82x | 7.09x | FAIL |
| 29_stencil_kernel | 17.408 | 0.157 | 3073.52x | 2.98x | PASS |
| 30_sci_py_laplacian | 0.173 | 15.769 | 30.53x | 0.01x | PASS |
| 31_pypde | 0.719 | 3.792 | 126.93x | 4.16x | PASS |

![alt text](heat3d_images/image-4.png)

Note: Numbers are obtained from an AMD Ryzen 3600 CPU

6 Cores @ 4.2GHz (Boost) 3.8GHz (Typical) Caches: L1 384KB, L2 3MB, L3 32MB 

DDR4 3200 RAM

# Automation Using Swiftpack