# Quality Threshold Clustering
###### Frederik S. Gade (s184260) | 27/09/20

## Introduction
>QT (Quality Threshold) Clustering is an algorithm that groups multi-dimensional vectors into high quality clusters. Quality is ensured by finding large cluster whose diameter does not exceed a given user-defined diameter threshold.
>This method prevents dissimilar vectors from being forced under the same cluster and ensures that only good quality clusters will be formed. [1]

From this description, QT clustering may sound like the optimal method for clustering under pretty much any circumstance, but it has one crucial bottleneck: performance. 
Therefore it is crucial for any good implementation of the algorithm to implement as many optimisations as possible, to both reduce the time complexity of the algorithm, but also - to a high degree - the constants associated with it.

## Unaltered algorithm [2]
![QT Algorithm](https://github.com/FSGade/julia_course/blob/master/figures/QT_alg.png)

## Optimisations & improvements
### Data structure: Matrices
The input dataset is a list of n points each with dimension m, making it possible to represent as an ![f1] matrix of floats (`Float64` in Julia), such that each column represents a point (consistent with the column-major order in Julia). Reading the file once would require that this matrix is constructed via concatenation - changing the dimension of the matrix for every new points added. 
It seemed to be faster to read the file twice: first just counting the lines using `countlines()` in a try statement to make sure the file exists, preallocating an empty ![f1] matrix, and reading the file a second time to insert the points in the matrix.

#### Distance matrix
This matrix `datapoints` is used to create a Euclidean distance matrix by computing the distance between each column in a pairwise fashion. Since this matrix is symmetric (`dists[i, j] = dists[j, i]`), we can simplify such that we only calculate half the amount of distances. Furthermore, this method can be optimised by using the code from the [JuliaStats/Distances.jl](https://github.com/JuliaStats/Distances.jl/) package, which separates the squared difference into three terms `(x - y)^2 = dot(x, x) + dot(y, y) - 2*dot(x, y)`, where the last term can be calculated very efficiently using matrix multiplication (BLAS).

```julia
# Part of get_dists! - filling the pre-allocated matrix r
mul!(r, a', a)
sa2 = sumsq_percol(a) # Dot product of each point with itself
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
Using this approach instead of a naïve pairwise distance calculation (with `@inbounds` and `@simd`) decreases runtime 5-fold (~5 sec to ~1 sec). It should be noted, that this method does consistently yield the same result, but not the exact same values as the naïve method, because of floating point errors. In regards to this, I have confirmed that the difference between the two methods for all calculations in my dataset does not exceed `1e-10` for any distance in my data sets, and yields the same output.

#### BitSets and neighbours
Naïvely, to represent the clusters consisting of these points, we could use a list of integers, where each integer represents the index of the column containing the point k in `datapoints[:, k]` ![f2].
Instead of using lists of integers, it is much more efficient to use Julia's type `BitSet`, which is a sorted set of `Int`s implemented as a bit string, making it perfect for our use-case, since the cluster indices are dense. Using `BitSet`s comes with further advantages:
1. It makes it possible for us to efficiently check if the candidate cluster of any point k contains any elements from our best cluster in each iteration, such that we can avoid recalculating the candidates that do not overlap with the points we remove (as explained later). 
2. Setting up a list of neighbours (points for which the distance to the point is less than the threshold) for each point as `BitSet`s, removing the points in the best cluster from all 'lists' of neighbouring points is also very efficient.
3. The `BitSet` is already sorted, making printing a pretty, sorted output computationally efficient!


Other data structures might be considered to optimise the code further, such as static arrays - [JuliaArrays/StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl), `SymmetricMatrix` from LinearAlgebra - or maybe `IntSet` [JuliaCollections/DataStructures.jl](https://github.com/JuliaCollections/DataStructures.jl) instead of `BitSet`. Also, one might limit the number of allocations by preallocating more data structures to speed up the code.

### Algorithm: Diameter cache
When creating a single candidate cluster, one normally has to consider all other points in the dataset as the closest point. Introducing, firstly, an array of neighbours (`Array{BitSet, 1}`) constrains the number of points we have to consider for the candidate cluster. But looking at the original algorithm, we then need to add the point which expands the cluster diameter the least. Instead of calculating the cluster diameter for each new included point, one can create a 'diameter cache'.

This data structure is a vector of floats containing the maximum distance of the neighbouring points to the cluster. This is done by updating the distance cache for every added point, such that it contains the maximum distance of any point in the cluster to the candidate point - which is, in fact, the cluster diameter. Using `view`s and simple comparisons in the loop, the cache is updated and the minimum value is found efficiently.

```julia
# Called k times for a candidate cluster of length k (in generate_candidate)
function update_diameter_cache!(diameter_cache::Array{Float64,1},
        dists::Array{Float64,2}, seed_neighbours::Array{Int64,1},
        last_added::Int64, threshold::Float64)
    min_index = 1
    min_dist = threshold + 1
    @inbounds for (i, (cached_dist, new_dist)) in enumerate(zip(diameter_cache,
            view(dists, seed_neighbours, last_added)))
        @inbounds diameter_cache[i] = cached_dist > new_dist ? cached_dist : new_dist
        @inbounds (diameter_cache[i] < min_dist) &&
            ((min_index, min_dist) = (i, diameter_cache[i]))
    end
    min_index
end
```
Note that we use the Julia idiom `update_diameter_cache!` to indicate that the function mutates the first input.

### Algorithm: Redundant cluster computation
Looking visually at the algorithm in action can tell us a lot about the potential optimisations. As such, I have created a picture of the algorithm in action in 2D on 100 points (note: this was done in my Python version of the project). Here, the inner circle indicates the diameter of the candidate cluster and the outer circle indicates the maximum diameter (threshold).

![Clustering progress](https://github.com/FSGade/julia_course/blob/master/figures/clustering_progress.png)

Looking at the output, we can realise two important optimisations.
1. When the best candidate cluster is chosen and removed from the data set, the other candidate clusters with no overlap of the best cluster do not have to be recalculated, and can be saved.
2. A lot of initial points (seeds) generate the same candidate cluster. It is evident from the method, that if two (or even, in general, `n`) seeds are each others closest neighbour, the resulting clusters will be identical. If a certain set of points has already been used to generate a candidate cluster during calculation of clusters, then if this set is found again, the output has already been calculated.

Respectively, the implementations to remedy these unnecessary computations are written below.

#### Retain clusters
This is done by using a vector of clusters (`BitSet`s) to store all the candidate clusters for each iteration. When the best cluster has been selected out of the first (and iteratively the `n`th) iteration, the data is updated using the function `update_data!`.

```julia
# Called after every 'best cluster' has been generated
function update_data!(unclustered, neighbours, candidate_clusters, best)
    setdiff!(unclustered, best)
    for unclustered_point in unclustered
        setdiff!(neighbours[unclustered_point], best)
        if !isdisjoint(candidate_clusters[unclustered_point], best)
            candidate_clusters[unclustered_point] = BitSet()
        end
    end
end
```
At first, the remaining point list `unclustered` is updated (using `setdiff!`, of course, since all of these operations are done on `BitSet`s). Next, the neighbour sets are updated, such that no removed points will be used in the next iteration. Lastly, if the best cluster and any of the candidate clusters share a point (using `!isdisjoint`), it is reset and evaluated all over in the next iteration.

#### Points yielding same candidate
To solve this, a `Dict` is created to store the cluster parts and associate them with the index of the pre-calculated cluster. This is done using the `hash` of our intermediate cluster as the key and its index as the value. If this intermediate is then found later, we just look it up in the `Dict`, and it can be skipped.

```julia
# Intermediate lengths for which to save in Dict
const SAVE_CLUSTER_VALS = (2, 3, 6, 9, 11, 23, 47, 106, 235, 551, 699)

# Reset for every 'best cluster'
calculated_dict = Dict{UInt64,Int64}()

# Function to look-up in dict
function find_cluster(candidate_cluster::BitSet, calculated_dict, seed::Int64)
    calculated_index = hash(candidate_cluster)
    found_seed = get(calculated_dict, calculated_index, 0)
    if found_seed === 0
        calculated_dict[calculated_index] = seed
    end
    found_seed
end

# In generate_candidate:
if length(candidate_cluster) in SAVE_CLUSTER_VALS
    found_seed = find_cluster(candidate_cluster, calculated_dict, seed)
    if found_seed !== 0
        return candidate_clusters[found_seed], candidate_diameters[found_seed]
    end
end
```
It is worth noting that the choice of `BitSet`s for our clusters is crucial in this process, since they are already sorted by definition, and therefore yield the same hash, even though the points are not added in the same order (as they would NOT be for different initial seeds).

## Runtime
Using commit `07c3265`, I created the following plot of runtime over number of points (created as subsets of the same 10000 3D point list) with an interval of 100 for lower counts (<1000) and 500 for higher counts. Here, the blue curve is found via the built-in `@time` macro in Julia on the main `QT()` function and the orange curve is found with the UNIX `time` command, which includes system and compile time.

![Runtime](https://github.com/FSGade/julia_course/blob/master/figures/runtime.png)

For the newest commit (`06ee4cc`), runtime has improved to about 10 seconds using `@time` and ~12 using UNIX `time`.


Comparing this to the algorithm implemented in Python, the difference is otherworldly, as I probably won't even have to demonstrate. Julia really is the perfect compromise between compiled and interpreted languages, and I will definitely be using it in the future!

--- 
##### References
[1]: Chem-Agilent, 2005, [https://www.chem-agilent.com/cimg/qt_clustering.pdf](https://www.chem-agilent.com/cimg/qt_clustering.pdf)

[2]: Heyer, L. J. (1999). Exploring Expression Data: Identification and Analysis of Coexpressed Genes. Genome Research, 9(11), 1106–1115. https://doi.org/10.1101/gr.9.11.1106 


[f1]: http://chart.apis.google.com/chart?cht=tx&chl=m\times{n}
[f2]: http://chart.apis.google.com/chart?cht=tx&chl=_{(1\leq{k}\leq{n})}