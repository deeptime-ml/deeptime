//
// Created by marscher on 7/24/17, adapted by clonker.
//


#pragma once

namespace deeptime::clustering::kmeans {

namespace detail {

/**
 * Assigns frames [begin, end) to their closest center, adds each frame to the sum of its center and counts it.
 */
template<typename Metric, typename T>
inline void assignAndAccumulate(const T *chunk, const T *centers, std::size_t begin, std::size_t end,
                                std::size_t n_centers, std::size_t dim, int *assignments, T *sums,
                                std::size_t *counts) {
    for (auto i = begin; i < end; ++i) {
        const T *frame = chunk + i * dim;
        std::size_t argMinDist = 0;
        // the squared distance has the same argmin
        auto minDist = Metric::compute_squared(frame, centers, dim);
        for (std::size_t j = 1; j < n_centers; ++j) {
            auto dist = Metric::compute_squared(frame, centers + j * dim, dim);
            if (dist < minDist) {
                minDist = dist;
                argMinDist = j;
            }
        }
        assignments[i] = static_cast<int>(argMinDist);
        ++counts[argMinDist];
        T *sum = sums + argMinDist * dim;
        for (std::size_t d = 0; d < dim; ++d) {
            sum[d] += frame[d];
        }
    }
}

}

template<typename Metric, typename T>
inline std::tuple<np_array<T>, np_array<int>> cluster(const np_array_nfc<T> &np_chunk,
                                                      const np_array_nfc<T> &np_centers, int n_threads) {
    if (np_chunk.ndim() != 2) {
        throw std::runtime_error(R"(Number of dimensions of "chunk" ain't 2.)");
    }
    if (np_centers.ndim() != 2) {
        throw std::runtime_error(R"(Number of dimensions of "centers" ain't 2.)");
    }

    auto n_frames = static_cast<std::size_t>(np_chunk.shape(0));
    auto dim = static_cast<std::size_t>(np_chunk.shape(1));

    if (dim == 0) {
        throw std::invalid_argument("chunk dimension must be larger than zero.");
    }

    auto n_centers = static_cast<std::size_t>(np_centers.shape(0));
    const T* chunk = np_chunk.data();
    const T* centers = np_centers.data();
    np_array<int> assignments({static_cast<py::ssize_t>(n_frames)});
    auto assignmentsPtr = assignments.mutable_data();

    /* initialize centers_counter and new_centers with zeros */
    std::vector<std::size_t> shape = {n_centers, dim};
    py::array_t<T> newCenters(shape);
    auto* newCentersPtr = newCenters.mutable_data();
    std::fill(newCentersPtr, newCentersPtr + newCenters.size(), 0.0);
    std::vector<std::size_t> centers_counter(n_centers, 0);

    /* do the clustering */
    if (n_threads <= 1) {
        detail::assignAndAccumulate<Metric>(chunk, centers, 0, n_frames, n_centers, dim, assignmentsPtr,
                                            newCentersPtr, centers_counter.data());
    } else {
        auto nThreads = static_cast<std::size_t>(n_threads);
        // one accumulator per thread, merged in thread order below
        std::vector<std::vector<T>> threadSums(nThreads);
        std::vector<std::vector<std::size_t>> threadCounts(nThreads);

        auto worker = [&](std::size_t tid, std::size_t nWorkers) {
            threadSums[tid].assign(n_centers * dim, 0);
            threadCounts[tid].assign(n_centers, 0);
            detail::assignAndAccumulate<Metric>(chunk, centers, n_frames * tid / nWorkers,
                                                n_frames * (tid + 1) / nWorkers, n_centers, dim, assignmentsPtr,
                                                threadSums[tid].data(), threadCounts[tid].data());
        };
#if defined(USE_OPENMP)
        omp_set_num_threads(n_threads);

#pragma omp parallel
        {
            worker(static_cast<std::size_t>(omp_get_thread_num()), static_cast<std::size_t>(omp_get_num_threads()));
        }
#else
        {
            std::vector<deeptime::thread::scoped_thread> threads;
            threads.reserve(nThreads);
            for (std::size_t tid = 0; tid < nThreads; ++tid) {
                threads.emplace_back(worker, tid, nThreads);
            }
        }
#endif
        for (std::size_t tid = 0; tid < nThreads; ++tid) {
            if (threadSums[tid].empty()) {
                continue;  // fewer threads than requested
            }
            std::transform(threadSums[tid].begin(), threadSums[tid].end(), newCentersPtr, newCentersPtr,
                           std::plus<T>());
            std::transform(threadCounts[tid].begin(), threadCounts[tid].end(), centers_counter.begin(),
                           centers_counter.begin(), std::plus<std::size_t>());
        }
    }

    for (std::size_t i = 0; i < n_centers; ++i) {
        if (centers_counter[i] == 0) {
            std::copy(centers + i * dim, centers + (i + 1) * dim, newCentersPtr + i * dim);
        } else {
            for (std::size_t j = 0; j < dim; ++j) {
                newCentersPtr[i * dim + j] /= static_cast<T>(centers_counter[i]);
            }
        }
    }

    return std::make_tuple(newCenters, std::move(assignments));
}

template<typename Metric, typename T>
inline std::tuple<np_array_nfc<T>, int, int, np_array<T>> cluster_loop(
        const np_array_nfc<T> &np_chunk, const np_array_nfc<T> &np_centers,
        int n_threads, int max_iter, T tolerance, py::object &callback) {
    int it = 0;
    bool converged = false;
    T rel_change;
    auto prev_cost = static_cast<T>(0);
    auto currentCenters = np_centers;

    std::vector<T> inertias;
    if (max_iter > 0) {
        inertias.reserve(max_iter);

        do {
            auto clusterResult = cluster<Metric>(np_chunk, currentCenters, n_threads);
            currentCenters = std::get<0>(clusterResult);
            const auto &assignments = std::get<1>(clusterResult);
            auto cost = costFunction<Metric>(np_chunk, currentCenters, assignments, n_threads);
            inertias.push_back(cost);
            rel_change = (cost != 0.0) ? std::abs(cost - prev_cost) / cost : 0;
            prev_cost = cost;
            if (rel_change <= tolerance) {
                converged = true;
            } else {
                if (!callback.is_none()) {
                    /* Acquire GIL before calling Python code */
                    py::gil_scoped_acquire acquire;
                    callback();
                }
            }

            it += 1;
        } while (it < max_iter && !converged);
    }
    int res = max_iter <= 0 || converged ? 0 : 1;
    np_array<T> npInertias({static_cast<py::ssize_t>(inertias.size())});
    std::copy(inertias.begin(), inertias.end(), npInertias.mutable_data());
    return std::make_tuple(currentCenters, res, it, npInertias);
}

template<typename Metric, typename T>
inline T costAssignFunction(const np_array_nfc<T> &np_data, const np_array_nfc<T> &np_centers, int n_threads) {
    auto assignments = assign_chunk_to_centers<Metric>(np_data, np_centers, n_threads);
    return costFunction<Metric>(np_data, np_centers, assignments, n_threads);
}

template<typename Metric, typename T>
inline T costFunction(const np_array_nfc<T> &np_data, const np_array_nfc<T> &np_centers,
                      const np_array<int> &assignments, int n_threads) {
    auto data = np_data.template unchecked<2>();
    auto centers = np_centers.template unchecked<2>();

    T value = static_cast<T>(0);
    auto n_frames = static_cast<std::size_t>(np_data.shape(0));
    auto dim = static_cast<std::size_t>(np_data.shape(1));
    auto assignmentsPtr = assignments.data();
    #ifdef USE_OPENMP
    omp_set_num_threads(n_threads);
    #endif

    #pragma omp parallel for reduction(+:value) default(none) firstprivate(n_frames, data, centers, assignmentsPtr, dim)
    for (std::size_t i = 0; i < n_frames; i++) {
        auto l = Metric::compute(&data(i, 0), &centers(assignmentsPtr[i], 0), dim);
        {
            value += l * l;
        }
    }
    return value;
}

template<typename Metric, typename dtype>
inline np_array<dtype> initKmeansPlusPlus(const np_array_nfc<dtype> &data, std::size_t k,
                                   std::int64_t seed, int n_threads, py::object &callback) {
    if (static_cast<std::size_t>(data.shape(0)) < k) {
        std::stringstream ss;
        ss << "not enough data to initialize desired number of centers.";
        ss << "Provided frames (" << data.shape(0) << ") < n_centers (" << k << ").";
        throw std::invalid_argument(ss.str());
    }

#ifdef USE_OPENMP
    omp_set_num_threads(n_threads);
#endif

    if (data.ndim() != 2) {
        throw std::invalid_argument("input data does not have two dimensions.");
    }

    auto dim = static_cast<std::size_t>(data.shape(1));
    auto nFrames = static_cast<std::size_t>(data.shape(0));

    // random generator
    auto generator = seed < 0 ? rnd::randomlySeededGenerator() : rnd::seededGenerator(seed);
    std::uniform_int_distribution<std::int64_t> uniform(0, nFrames - 1);
    std::uniform_real_distribution<double> uniformReal(0, 1);

    // number of trials before choosing the data point with the best potential
    auto nTrials = static_cast<std::size_t>(2 + std::log(k));

    np_array<dtype> centers({k, dim});

    const dtype* dataPtr = data.data();
    dtype* centersPtr = centers.mutable_data();

    // precompute xx
    auto dataNormsSquared = precomputeXX(dataPtr, nFrames, dim);

    {
        // select first center random uniform
        auto firstCenterIx = uniform(generator);
        // copy first center into centers array
        util::assignCenter(firstCenterIx, dim, dataPtr, centersPtr);
        // perform callback
        if (!callback.is_none()) {
            py::gil_scoped_acquire acquire;
            callback();
        }
    }

    // one row of nFrames distances per candidate and one for the distances to the closest center so far
    std::unique_ptr<dtype[]> rows(new dtype[(nTrials + 1) * nFrames]);
    std::size_t currentRow = 0;
    {
        Distances<dtype> distances = computeDistances<true, Metric>(
                centersPtr, 1, // 1 center picked
                dataPtr, nFrames, // data set
                dim, // dimension
                nullptr, dataNormsSquared.get() // yy precomputed
        );
        std::copy(distances.begin(), distances.end(), rows.get());
    }

    double currentPotential {0};
    std::vector<dtype> distancesCumsum (nFrames, 0);

    {
        // compute cumulative sum of distances and sum over all distances as last element of cumsum
        std::partial_sum(rows.get(), rows.get() + nFrames, distancesCumsum.begin());
        currentPotential = distancesCumsum.back();
    }

    auto trialGenerator = [&generator, uniformReal, &currentPotential]() mutable {
        return currentPotential * uniformReal(generator);
    };

#ifdef USE_OPENMP
    auto maxThreads = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
#else
    std::size_t maxThreads = 1;
#endif

    std::vector<double> trialValues (nTrials, 0);
    std::vector<std::size_t> candidatesIds (nTrials, 0);
    std::vector<double> candidatesPotentials (nTrials, 0);
    std::vector<dtype> candidatesCoords (nTrials * dim, 0);
    std::vector<double> candidatesNormsSquared (nTrials, 0);
    std::vector<dtype*> candidatesRows (nTrials, nullptr);
    std::vector<dtype> threadPotentials (maxThreads * nTrials, 0);
    for(std::size_t c = 1; c < k; ++c) {
        // fill trial values with potential-weighted uniform dist.
        std::generate(std::begin(trialValues), std::end(trialValues), trialGenerator);
        std::sort(std::begin(trialValues), std::end(trialValues));

        // look for trial values in cumsum of distances
        {
            // since trial values are sorted we can make binary search on cumsum and take lower bound of previous
            // search as begin of next search
            auto currentLowerIt = distancesCumsum.begin();
            for(std::size_t i = 0; i < trialValues.size(); ++i) {
                currentLowerIt = std::lower_bound(currentLowerIt, distancesCumsum.end(), trialValues[i]);
                if (currentLowerIt != distancesCumsum.end()) {
                    candidatesIds[i] = static_cast<std::size_t>(std::distance(distancesCumsum.begin(), currentLowerIt));
                } else {
                    candidatesIds[i] = nFrames - 1;
                }
                // copy frame to candidates coords storage
                std::copy(dataPtr + candidatesIds[i] * dim, dataPtr + candidatesIds[i] * dim + dim,
                          candidatesCoords.begin() + i*dim);
            }
        }

        const dtype* distancesPtr = rows.get() + currentRow * nFrames;
        for (std::size_t trial = 0; trial < nTrials; ++trial) {
            const dtype* coords = candidatesCoords.data() + trial * dim;
            candidatesNormsSquared[trial] = std::inner_product(coords, coords + dim, coords, static_cast<double>(0));
            // candidates write to the rows that do not hold the current distances
            candidatesRows[trial] = rows.get() + (trial < currentRow ? trial : trial + 1) * nFrames;
        }

        // one pass over the frames: distance to each candidate, capped by the current distance, and its sum
        std::fill(threadPotentials.begin(), threadPotentials.end(), static_cast<dtype>(0));
#pragma omp parallel
        {
#ifdef USE_OPENMP
            auto tid = static_cast<std::size_t>(omp_get_thread_num());
            auto nWorkers = static_cast<std::size_t>(omp_get_num_threads());
#else
            std::size_t tid = 0, nWorkers = 1;
#endif
            std::vector<dtype> potentials (nTrials, 0);
            for (std::size_t frame = nFrames * tid / nWorkers; frame < nFrames * (tid + 1) / nWorkers; ++frame) {
                const dtype* frameCoords = dataPtr + frame * dim;
                auto frameNormSquared = dataNormsSquared[frame];
                auto currentDistance = distancesPtr[frame];
                for (std::size_t trial = 0; trial < nTrials; ++trial) {
                    auto dist = squaredDistance<Metric>(candidatesCoords.data() + trial * dim, frameCoords, dim,
                                                        candidatesNormsSquared[trial], frameNormSquared);
                    dist = std::min(dist, currentDistance);
                    candidatesRows[trial][frame] = dist;
                    potentials[trial] += dist;
                }
            }
            std::copy(potentials.begin(), potentials.end(), threadPotentials.begin() + tid * nTrials);
        }
        for (std::size_t trial = 0; trial < nTrials; ++trial) {
            dtype trialPotential{0};
            for (std::size_t tid = 0; tid < maxThreads; ++tid) {
                trialPotential += threadPotentials[tid * nTrials + trial];
            }
            candidatesPotentials[trial] = trialPotential;
        }

        // best candidate
        auto argminIt = std::min_element(candidatesPotentials.begin(), candidatesPotentials.end());
        auto bestCandidateIx = static_cast<std::size_t>(std::distance(candidatesPotentials.begin(), argminIt));
        auto bestCandidateId = candidatesIds[bestCandidateIx];

        // update with best candidate and repeat or stop
        currentPotential = candidatesPotentials[bestCandidateIx];
        // the row of the best candidate now holds the distances to the closest center
        currentRow = bestCandidateIx < currentRow ? bestCandidateIx : bestCandidateIx + 1;
        // update cumsum
        std::partial_sum(candidatesRows[bestCandidateIx], candidatesRows[bestCandidateIx] + nFrames,
                         distancesCumsum.begin());
        // set center
        util::assignCenter(bestCandidateId, dim, dataPtr, centersPtr + c * dim);

        // perform callback
        if (!callback.is_none()) {
            py::gil_scoped_acquire acquire;
            callback();
        }
    }
    return centers;
}

namespace util {
template<typename dtype, typename itype>
inline void assignCenter(itype frameIndex, std::size_t dim, const dtype *const data, dtype *const centers) {
    std::copy(data + frameIndex * dim, data + frameIndex * dim + dim, centers);
}
}

}
