# Quality Threshold Clustering
###### Frederik S. Gade (s184260) | 27/09/20

## Introduction
>QT (Quality Threshold) Clustering is an algorithm that groups multi-dimensional vectors into high quality clusters. Quality is ensured by finding large cluster whose diameter does not exceed a given user-defined diameter threshold.
>This method prevents dissimilar vectors from being forced under the same cluster and ensures that only good quality clusters will be formed. [1]

QT Clustering.

## Unaltered algorithm
![QT Algorithm](https://github.com/FSGade/julia_course/blob/master/figures/QT_alg.png)

## Optimisations & improvements
### Data structure: Matrices
The input dataset is a list of n points each with dimension m, making it possible to represent as an ![f1] matrix of floats (`Float64` in Julia), such that each column represents a point (consistent with the column-major order in Julia). Reading the file once would require that this matrix is constructed via concatenation - changing the dimension of the matrix for every new points added. 
It seemed to be faster to read the file twice: first just counting the lines using `countlines()` in a try statement to make sure the file exists, preallocating an empty ![f1] matrix, and reading the file a second time to insert the points in the matrix.

#### Distance matrix
This matrix `datapoints` is used to create a Euclidean distance matrix by computing the distance between each column in a pairwise fashion. Since this matrix is symmetric (`dists[i, j] = dists[j, i]`), we can simplify such that we only calculate half the amount of distances. Furthermore, this method can be optimised by using the code from the [JuliaStats/Distances.jl](https://github.com/JuliaStats/Distances.jl/) package, which separates the squared difference into three terms `(x - y)^2 = dot(x, x) + dot(y, y) - 2*dot(x,y)`, where the last term can be calculated very efficiently using matrix multiplication (BLAS).

```julia
mul!(r, a', a)
sa2 = sumsq_percol(a)
@inbounds for j = 1:n
    for i = 1:(j - 1)
        @inbounds r[i, j] = r[j, i]
    end
    r[j, j] = 0
    sa2j = sa2[j]
    @simd for i = (j + 1):n
        r[i, j] = sqrt(max(sa2[i] + sa2j - 2 * r[i, j], 0))
    end
end
```
Using this approach instead of a naïve pairwise distance calculation (with `@inbounds` and `@simd`) decreases runtime 5-fold (~5 sec to ~1 sec).

#### BitSets and neighbours
Naïvely, to represent the clusters consisting of these points, we could use a list of integers, where each integer represents the index of the column containing the point k in `datapoints[:, k]` ![f2].
Instead of using lists of integers, it is much more efficient to use Julia's type `BitSet`, which is a sorted set of `Int`s implemented as a bit string, making it perfect for our use-case, since the cluster indices are dense. Using `BitSet`s comes with further advantages:
1. It makes it possible for us to efficiently check if the candidate cluster of any point k contains any elements from our best cluster in each iteration, such that we can avoid recalculating the candidates that do not overlap with the points we remove (using `isdisjoint()`). 
2. Setting up a list of neighbours (points for which the distance to the point is less than the threshold) for each point as `BitSet`s, removing the points in the best cluster from all 'lists' of neighbouring points is also very efficient.
3. The `BitSet` is already sorted, making printing a pretty, sorted output computationally efficient!


### Algorithm: Diameter cache
When creating a single candidate cluster, one normally has to consider all other points in the dataset as the closest point. Introducing, firstly, an array of neighbours (`Array{BitSet, 1}`) constrains the number of points we have to consider for the candidate cluster. 

### Algorithm: Retain clusters
![Clustering progress](https://github.com/FSGade/julia_course/blob/master/figures/clustering_progress.png)


### Algorithm: Points yielding same candidate


## Runtime

Using commit `07c3265`, I created the following plot of runtime over number of points (created as subsets of the same 10000 3D point list) with an interval of 100 for lower counts (<1000) and 500 for higher counts. Here, the blue curve is found via the built-in `@time` macro in Julia on the main `QT()` function and the orange curve is found with the UNIX `time` command, which includes system and compile time.

![Runtime](https://github.com/FSGade/julia_course/blob/master/figures/runtime.png)
For the newest commit, runtime
---
##### References
[1]: Chem-Agilent, 2005, [https://www.chem-agilent.com/cimg/qt_clustering.pdf](https://www.chem-agilent.com/cimg/qt_clustering.pdf)

[f1]: http://chart.apis.google.com/chart?cht=tx&chl=m\times{n}
[f2]: http://chart.apis.google.com/chart?cht=tx&chl=_{(1\leq{k}\leq{n})}