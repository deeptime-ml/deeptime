//
// Created by marscher on 7/24/17, adapted by clonker.
//


#pragma once

namespace deeptime::clustering::kmeans {

namespace detail {

template<typename T>
inline void checkShapes(const np_array_nfc<T> &np_chunk, const np_array_nfc<T> &np_centers) {
    if (np_chunk.ndim() != 2) {
        throw std::runtime_error(R"(Number of dimensions of "chunk" ain't 2.)");
    }
    if (np_centers.ndim() != 2) {
        throw std::runtime_error(R"(Number of dimensions of "centers" ain't 2.)");
    }
    if (np_chunk.shape(1) == 0) {
        throw std::invalid_argument("chunk dimension must be larger than zero.");
    }
    if (np_chunk.shape(1) != np_centers.shape(1)) {
        throw std::invalid_argument("dimension mismatch of chunk and centers.");
    }
}

/**
 * Range of thread tid if n items are split into contiguous blocks, like a static OpenMP schedule.
 */
inline std::pair<std::size_t, std::size_t> threadRange(std::size_t n, std::size_t tid, std::size_t nWorkers) {
    auto size = n / nWorkers;
    auto rest = n % nWorkers;
    auto begin = tid * size + std::min(tid, rest);
    return {begin, begin + size + (tid < rest ? 1 : 0)};
}

/**
 * Calls fun(tid, nWorkers) on each of n_threads threads.
 */
template<typename F>
inline void runThreads(int n_threads, F &&fun) {
    if (n_threads <= 1) {
        fun(std::size_t{0}, std::size_t{1});
        return;
    }
#if defined(USE_OPENMP)
    omp_set_num_threads(n_threads);

#pragma omp parallel
    {
        fun(static_cast<std::size_t>(omp_get_thread_num()), static_cast<std::size_t>(omp_get_num_threads()));
    }
#else
    auto nThreads = static_cast<std::size_t>(n_threads);
    std::vector<deeptime::thread::scoped_thread> threads;
    threads.reserve(nThreads);
    for (std::size_t tid = 0; tid < nThreads; ++tid) {
        threads.emplace_back(std::ref(fun), tid, nThreads);
    }
#endif
}

/**
 * What one thread collects, merged in thread order afterwards.
 */
template<typename T>
struct ThreadAccumulator {
    std::vector<T> sums;
    std::vector<std::size_t> counts;
    T cost {0};
    bool active {false};

    void reset(std::size_t n_centers, std::size_t dim) {
        sums.assign(n_centers * dim, 0);
        counts.assign(n_centers, 0);
        cost = 0;
        active = true;
    }
};

/**
 * Writes the mean of the frames assigned to each center to newCenters, centers without frames stay.
 */
template<typename T>
inline void meansOfAssignedFrames(const std::vector<ThreadAccumulator<T>> &accumulators, const T *centers,
                                  std::size_t n_centers, std::size_t dim, T *newCenters) {
    std::fill(newCenters, newCenters + n_centers * dim, static_cast<T>(0));
    std::vector<std::size_t> counts(n_centers, 0);
    for (const auto &accumulator : accumulators) {
        if (!accumulator.active) {
            continue;  // fewer threads than requested
        }
        std::transform(accumulator.sums.begin(), accumulator.sums.end(), newCenters, newCenters, std::plus<T>());
        std::transform(accumulator.counts.begin(), accumulator.counts.end(), counts.begin(), counts.begin(),
                       std::plus<std::size_t>());
    }
    for (std::size_t i = 0; i < n_centers; ++i) {
        if (counts[i] == 0) {
            std::copy(centers + i * dim, centers + (i + 1) * dim, newCenters + i * dim);
        } else {
            for (std::size_t j = 0; j < dim; ++j) {
                newCenters[i * dim + j] /= static_cast<T>(counts[i]);
            }
        }
    }
}

/**
 * Assigns frames [begin, end) to their closest center, adds each frame to the sum of its center and counts it.
 */
template<typename Metric, typename T>
inline void assignAndAccumulate(const T* chunk, const DistancesToPoints<Metric, T>& toCenters, std::size_t begin,
                                std::size_t end, std::size_t dim, int *assignments, T *sums, std::size_t *counts) {
    std::vector<T> distances(toCenters.size());
    for (auto i = begin; i < end; ++i) {
        const T *frame = chunk + i * dim;
        toCenters.compute(frame, distances.data());
        std::size_t argMinDist = 0;
        auto minDist = distances[0];
        for (std::size_t j = 1; j < distances.size(); ++j) {
            if (distances[j] < minDist) {
                minDist = distances[j];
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

/**
 * Lloyd iterations that only search for the closest center of a frame if it may have changed. This is decided by
 * an upper bound on the distance of a frame to its center and a lower bound on its distance to all other centers
 * (Hamerly, SDM 2010). Assignments and centers are the same as without the bounds. Only the Euclidean metric uses the
 * bounds, for other metrics every frame is searched.
 */
template<typename Metric, typename T>
class BoundedLloyd {
public:
    BoundedLloyd(const T *chunk, std::size_t n_frames, std::size_t dim, std::size_t n_centers, int n_threads)
            : chunk(chunk), n_frames(n_frames), dim(dim), n_centers(n_centers), n_threads(n_threads),
              assignments(n_frames, 0), upper(n_frames, 0), lower(n_frames, 0), halfDistances(n_centers, 0),
              accumulators(static_cast<std::size_t>(std::max(n_threads, 1))),
              roundoff(static_cast<T>(dim + 8) * std::numeric_limits<T>::epsilon()) {}

    /**
     * Assigns the frames to their closest centers and returns the sum of squared distances to them. From the second
     * call on, centers must be the newCenters of the previous update.
     */
    T assign(const T *centers) {
        for (auto &accumulator : accumulators) {
            accumulator.active = false;
        }
        // rounding must not make a center look closer than it is
        const T inflated = 1 + 4 * roundoff;
        const T deflated = 1 - roundoff;
        DistancesToPoints<Metric, T> toCenters(centers, n_centers, dim);
        runThreads(n_threads, [&](std::size_t tid, std::size_t nWorkers) {
            accumulators[tid].reset(n_centers, dim);
            T *sums = accumulators[tid].sums.data();
            std::size_t *counts = accumulators[tid].counts.data();
            std::vector<T> distances(n_centers);
            T cost = 0;
            auto [begin, end] = threadRange(n_frames, tid, nWorkers);
            for (auto i = begin; i < end; ++i) {
                const T *frame = chunk + i * dim;
                auto center = static_cast<std::size_t>(assignments[i]);
                // written such that NaNs lead to a search
                if (!(boundsValid && upper[i] * inflated < std::max(halfDistances[center], lower[i]))) {
                    T secondSquared;
                    toCenters.compute(frame, distances.data());
                    center = closestCenter(distances, secondSquared);
                    assignments[i] = static_cast<int>(center);
                    lower[i] = std::sqrt(secondSquared) * deflated;
                    upper[i] = Metric::compute(frame, centers + center * dim, dim);
                }
                // otherwise upper[i] is the exact distance to the center, see updateBounds
                cost += upper[i] * upper[i];
                ++counts[center];
                T *sum = sums + center * dim;
                for (std::size_t d = 0; d < dim; ++d) {
                    sum[d] += frame[d];
                }
            }
            accumulators[tid].cost = cost;
        });
        T cost = 0;
        for (const auto &accumulator : accumulators) {
            if (accumulator.active) {
                cost += accumulator.cost;
            }
        }
        return cost;
    }

    /**
     * Writes the means of the frames assigned by the last call to assign to newCenters.
     */
    void update(const T *centers, T *newCenters) {
        meansOfAssignedFrames(accumulators, centers, n_centers, dim, newCenters);
        if constexpr (useBounds) {
            updateBounds(centers, newCenters);
        }
    }

private:

    /**
     * Index of the smallest squared distance, first one in case of ties, and the second smallest squared distance.
     */
    static std::size_t closestCenter(const std::vector<T> &distances, T &secondSquared) {
        std::size_t argMinDist = 0;
        auto minDist = distances[0];
        secondSquared = std::numeric_limits<T>::infinity();
        for (std::size_t j = 1; j < distances.size(); ++j) {
            auto dist = distances[j];
            if (dist < minDist) {
                secondSquared = minDist;
                minDist = dist;
                argMinDist = j;
            } else if (dist < secondSquared) {
                secondSquared = dist;
            }
        }
        return argMinDist;
    }

    void updateBounds(const T *centers, const T *newCenters) {
        // largest and second largest distance a center moved
        std::size_t farthest = 0;
        T farthestMovement = 0;
        T secondMovement = 0;
        boundsValid = true;
        for (std::size_t j = 0; j < n_centers; ++j) {
            auto movement = Metric::compute(newCenters + j * dim, centers + j * dim, dim);
            if (!std::isfinite(movement)) {
                boundsValid = false;
            }
            movement *= 1 + roundoff;
            if (movement > farthestMovement) {
                secondMovement = farthestMovement;
                farthestMovement = movement;
                farthest = j;
            } else if (movement > secondMovement) {
                secondMovement = movement;
            }
        }

        const T deflated = 1 - 2 * std::numeric_limits<T>::epsilon();
        runThreads(n_threads, [&](std::size_t tid, std::size_t nWorkers) {
            auto [begin, end] = threadRange(n_frames, tid, nWorkers);
            for (auto i = begin; i < end; ++i) {
                auto center = static_cast<std::size_t>(assignments[i]);
                upper[i] = Metric::compute(chunk + i * dim, newCenters + center * dim, dim);
                // the other centers came closer by at most the largest movement among them
                auto movement = center == farthest ? secondMovement : farthestMovement;
                lower[i] = std::max(lower[i] - movement, static_cast<T>(0)) * deflated;
            }
        });

        // half the distance of each center to its closest other center
        runThreads(n_centers < 256 ? 1 : n_threads, [&](std::size_t tid, std::size_t nWorkers) {
            auto [begin, end] = threadRange(n_centers, tid, nWorkers);
            for (auto j = begin; j < end; ++j) {
                auto closest = std::numeric_limits<T>::infinity();
                for (std::size_t other = 0; other < n_centers; ++other) {
                    if (other != j) {
                        closest = std::min(closest, Metric::compute(newCenters + j * dim, newCenters + other * dim,
                                                                    dim));
                    }
                }
                halfDistances[j] = closest / 2 * (1 - roundoff);
            }
        });
    }

    const T *chunk;
    std::size_t n_frames, dim, n_centers;
    int n_threads;
    std::vector<int> assignments;
    // per frame: distance to its center and lower bound on the distance to all other centers
    std::vector<T> upper, lower;
    std::vector<T> halfDistances;
    std::vector<ThreadAccumulator<T>> accumulators;
    // relative error allowed for a computed distance
    T roundoff;
    // the bounds need the triangle inequality and distances that round like the Euclidean ones
    static constexpr bool useBounds = std::is_same<Metric, EuclideanMetric>::value;
    bool boundsValid {false};
};

}

template<typename Metric, typename T>
inline std::tuple<np_array<T>, np_array<int>> cluster(const np_array_nfc<T> &np_chunk,
                                                      const np_array_nfc<T> &np_centers, int n_threads) {
    detail::checkShapes(np_chunk, np_centers);

    auto n_frames = static_cast<std::size_t>(np_chunk.shape(0));
    auto dim = static_cast<std::size_t>(np_chunk.shape(1));
    auto n_centers = static_cast<std::size_t>(np_centers.shape(0));
    const T *chunk = np_chunk.data();
    const T *centers = np_centers.data();
    np_array<int> assignments({static_cast<py::ssize_t>(n_frames)});
    auto assignmentsPtr = assignments.mutable_data();

    std::vector<detail::ThreadAccumulator<T>> accumulators(static_cast<std::size_t>(std::max(n_threads, 1)));
    DistancesToPoints<Metric, T> toCenters(centers, n_centers, dim);
    detail::runThreads(n_threads, [&](std::size_t tid, std::size_t nWorkers) {
        accumulators[tid].reset(n_centers, dim);
        auto [begin, end] = detail::threadRange(n_frames, tid, nWorkers);
        detail::assignAndAccumulate(chunk, toCenters, begin, end, dim, assignmentsPtr,
                                    accumulators[tid].sums.data(), accumulators[tid].counts.data());
    });

    std::vector<std::size_t> shape = {n_centers, dim};
    py::array_t<T> newCenters(shape);
    detail::meansOfAssignedFrames(accumulators, centers, n_centers, dim, newCenters.mutable_data());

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
        detail::checkShapes(np_chunk, np_centers);
        inertias.reserve(max_iter);

        auto n_centers = static_cast<std::size_t>(np_centers.shape(0));
        auto dim = static_cast<std::size_t>(np_chunk.shape(1));
        detail::BoundedLloyd<Metric, T> lloyd(np_chunk.data(), static_cast<std::size_t>(np_chunk.shape(0)), dim,
                                              n_centers, n_threads);
        std::vector<T> centers(np_centers.data(), np_centers.data() + n_centers * dim);
        std::vector<T> newCenters(n_centers * dim);
        lloyd.assign(centers.data());
        do {
            lloyd.update(centers.data(), newCenters.data());
            centers.swap(newCenters);
            // cost of the new centers with the frames assigned to them
            auto cost = lloyd.assign(centers.data());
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

        std::vector<std::size_t> shape = {n_centers, dim};
        currentCenters = np_array_nfc<T>(shape);
        std::copy(centers.begin(), centers.end(), currentCenters.mutable_data());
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

    // In few dimensions xx - 2xy + yy with precomputed xx is cheapest, otherwise the squared differences.
    const bool useNorms = std::is_same<Metric, EuclideanMetric>::value && dim < 16;
    std::unique_ptr<double[]> dataNormsSquared;
    if (useNorms) {
        dataNormsSquared = precomputeXX(dataPtr, nFrames, dim);
    }
    const double* frameNormsSquared = dataNormsSquared.get();
    auto withNorms = [](const dtype* point, double pointNormSquared, const dtype* frame, double frameNormSquared,
                        std::size_t dim) {
        return squaredDistance<Metric>(point, frame, dim, pointNormSquared, frameNormSquared);
    };
    auto withoutNorms = [](const dtype* point, double, const dtype* frame, double, std::size_t dim) {
        return squaredDifferences<Metric>(point, frame, dim);
    };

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
    std::vector<dtype> candidatesCoords (nTrials * dim, 0);
    std::vector<double> candidatesNormsSquared (nTrials, 0);
    std::vector<double> candidatesPotentials (nTrials, 0);
    std::vector<dtype*> candidatesRows (nTrials, nullptr);
    // potentials are summed up per block of frames and then over the blocks, so that they do not depend on the
    // number of threads
    const std::size_t blockSize = 1024;
    const auto nBlocks = (nFrames + blockSize - 1) / blockSize;
    std::vector<double> blockPotentials (nBlocks * nTrials, 0);

    // One pass over the frames: distance to each candidate, capped by the current distance, is written to the row
    // of the candidate and summed up to its potential.
    auto passOverFrames = [&](const auto &squaredDistanceToFrame, const auto &normSquaredOfFrame,
                              std::size_t nCandidates) {
        const dtype* distancesPtr = rows.get() + currentRow * nFrames;
        for (std::size_t trial = 0; trial < nCandidates; ++trial) {
            const dtype* coords = candidatesCoords.data() + trial * dim;
            candidatesNormsSquared[trial] = std::inner_product(coords, coords + dim, coords, static_cast<double>(0));
            // candidates write to the rows that do not hold the current distances
            candidatesRows[trial] = rows.get() + (trial < currentRow ? trial : trial + 1) * nFrames;
        }
        std::fill(blockPotentials.begin(), blockPotentials.end(), 0.);
#pragma omp parallel
        {
#ifdef USE_OPENMP
            auto tid = static_cast<std::size_t>(omp_get_thread_num());
            auto nWorkers = static_cast<std::size_t>(omp_get_num_threads());
#else
            std::size_t tid = 0, nWorkers = 1;
#endif
            // local copies, the loop below is too hot to go through the captured references
            const dtype* const frames = dataPtr;
            const dtype* const coords = candidatesCoords.data();
            const double* const coordsNorms = candidatesNormsSquared.data();
            dtype* const* const candidatesRowsPtr = candidatesRows.data();
            double* const potentialsOfBlocks = blockPotentials.data();
            const auto nDims = dim;
            const auto potentialsPerBlock = nTrials;
            auto [beginBlock, endBlock] = detail::threadRange(nBlocks, tid, nWorkers);
            for (auto block = beginBlock; block < endBlock; ++block) {
                double* const potentials = potentialsOfBlocks + block * potentialsPerBlock;
                const auto end = std::min(nFrames, (block + 1) * blockSize);
                for (auto frame = block * blockSize; frame < end; ++frame) {
                    const dtype* frameCoords = frames + frame * nDims;
                    auto frameNormSquared = normSquaredOfFrame(frame);
                    auto currentDistance = distancesPtr[frame];
                    for (std::size_t trial = 0; trial < nCandidates; ++trial) {
                        auto dist = squaredDistanceToFrame(coords + trial * nDims, coordsNorms[trial], frameCoords,
                                                           frameNormSquared, nDims);
                        dist = std::min(dist, currentDistance);
                        candidatesRowsPtr[trial][frame] = dist;
                        potentials[trial] += dist;
                    }
                }
            }
        }
        for (std::size_t trial = 0; trial < nCandidates; ++trial) {
            double trialPotential{0};
            for (std::size_t block = 0; block < nBlocks; ++block) {
                trialPotential += blockPotentials[block * nTrials + trial];
            }
            candidatesPotentials[trial] = trialPotential;
        }
    };
    auto distancesToCandidates = [&](std::size_t nCandidates) {
        if (useNorms) {
            passOverFrames(withNorms, [frameNormsSquared](std::size_t frame) { return frameNormsSquared[frame]; },
                           nCandidates);
        } else {
            passOverFrames(withoutNorms, [](std::size_t) { return 0.; }, nCandidates);
        }
    };

    {
        // the first center is the only candidate and nothing caps its distances
        std::fill(rows.get(), rows.get() + nFrames, std::numeric_limits<dtype>::max());
        std::copy(centersPtr, centersPtr + dim, candidatesCoords.begin());
        distancesToCandidates(1);
        currentRow = 1;
    }

    double currentPotential {0};
    std::vector<double> distancesCumsum (nFrames, 0);
    // Summed in double, a float sum stops growing if there are many frames. xx - 2xy + yy can be slightly negative,
    // which must not make the sum decrease as it is searched by bisection.
    auto updateCumsum = [&distancesCumsum, nFrames](const dtype* distances) {
        double sum = 0;
        for (std::size_t frame = 0; frame < nFrames; ++frame) {
            sum += std::max(static_cast<double>(distances[frame]), 0.);
            distancesCumsum[frame] = sum;
        }
    };

    {
        // compute cumulative sum of distances and sum over all distances as last element of cumsum
        updateCumsum(rows.get() + currentRow * nFrames);
        currentPotential = distancesCumsum.back();
    }

    auto trialGenerator = [&generator, uniformReal, &currentPotential]() mutable {
        return currentPotential * uniformReal(generator);
    };

    std::vector<double> trialValues (nTrials, 0);
    std::vector<std::size_t> candidatesIds (nTrials, 0);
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

        distancesToCandidates(nTrials);

        // best candidate
        auto argminIt = std::min_element(candidatesPotentials.begin(), candidatesPotentials.end());
        auto bestCandidateIx = static_cast<std::size_t>(std::distance(candidatesPotentials.begin(), argminIt));
        auto bestCandidateId = candidatesIds[bestCandidateIx];

        // update with best candidate and repeat or stop
        currentPotential = candidatesPotentials[bestCandidateIx];
        // the row of the best candidate now holds the distances to the closest center
        currentRow = bestCandidateIx < currentRow ? bestCandidateIx : bestCandidateIx + 1;
        // update cumsum
        updateCumsum(candidatesRows[bestCandidateIx]);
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
