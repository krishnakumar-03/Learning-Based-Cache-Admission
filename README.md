## Important Links
- **Project Proposal:** https://docs.google.com/document/d/1jGBTGhp9q1LW1UyG7WfaMTZnzMOXj7YVdGABN1Pm-FQ/edit?usp=sharing
- **Brainstorming on Features:** https://docs.google.com/document/d/1oDIsYJ_O0KcOrfOdC89fDHDSuB1i_ul9BOANJazhvLo/edit?usp=sharing
- **Trace Metadata:** https://docs.google.com/spreadsheets/d/1vTeg8CQkSSsSESX5zmix1TguPxv2IgdwZRLIbQ9xIX0/edit?usp=sharing

## Results
- **2020_AlibabaBlock Baselines:** https://docs.google.com/spreadsheets/d/19YMCBqDIXeMPaY8rJw-jv33nArbxubzd8_FcCAcBNqY/edit?usp=sharing 
- **2020_TencentBlock Baselines:** https://docs.google.com/spreadsheets/d/1EV-hUKT5OSepueJBeos8KpbKFcTyfVKC6oieBcZ8OHY/edit?usp=sharing

## Background Information

##### Caching Basics
- [Performance Metrics](https://www.designgurus.io/course-play/grokking-system-design-fundamentals/doc/cache-performance-metrics)
    - Just bare bones basics about what makes a cache performant
    - Worry less about latencies, we can ignore this because all experiments will be simulated

##### Cache Admission
For all of these links, I would worry less about the details of their proposed design at first, and focus more on the background info discussed revolving around admission algorithms and why they help.
- [TinyLFU](https://medium.com/@gati.sahu/tinylfu-smarter-cache-admission-for-modern-systems-409328980dd3) - an existing proposed Cache Admission algorithm
    - It is short, whole thing is worth a skim.
    - There is also a full publication [here](https://arxiv.org/abs/1512.00727) if you want to read more about their design.
- [Filter](https://github.com/AlexSutila/CSE575-Group-Project/blob/main/Papers/filter.pdf) - an existing proposed Cache Admission algorithm
    - Abstract, introduction, section 3.3, and the entirety of section 4 are worth reading.
- [TinyCache](https://github.com/AlexSutila/CSE575-Group-Project/blob/main/Papers/tiny-cache.pdf) - an existing proposed Cache Admission algorithm
    - It is also relatively short, but probably a tricker read.

Biggest take-aways should be:
1. That **cache misses** cause **replacement/eviction algorithms** to run to make room for the new data (we can probably assume LRU for the entirety of this project to keep things simply)
2. That the data brought into the cache by a **cache miss** might not actually be data worth keeping (hence why we want a binary classifier to decide if the cache should ignore "bad" data)

## Relevant Libraries

### Simulation
There are three noteworthy repositories:
1. [LibCacheSim](https://github.com/1a1a11a/libCacheSim)
    - is the main repository which will drive simulations
    - it is worth noting that this simulator **does** support simulating cache admission algorithms
    - you do not need to know this codebase and we will likely not work with it directly
2. [LibCacheSim-Python](https://github.com/cacheMon/libCacheSim-python)
    - is the official python binding which can be used to run simulations conveniently using Python, using LibCacheSim as a backend
    - it is worth looking at their examples in this codebase, as they are relatively simple and show you how to run basic simulations
    - although this is what we will use to interface with LibCacheSim, it does not have bindings for LibCacheSim's admission algorithms
3. [LibCacheSim-Python-Fork](https://github.com/AlexSutila/libCacheSim-python) **(MOST IMPORTANT AS OF NOW)**
    - this is literally just a fork of LibCacheSim-Python, but implements bindings allowing us to run simulations with LibCacheSim's existing cache admission algorithms
    - it also includes support for creating custom admission policies, which is what we will need - a custom admission policy is where our inference with the binary classifier will be performed
    - we can use this directly for our project as it adheres to the requirements we need from a Python binding of LibCacheSim

The third repository is the repository which will hold the most significance for our use case, the docs can be found here: https://cachemon.github.io/libCacheSim-python/examples/plugins/

#### Dependencies
For linux:
1. cmake
2. python3
3. g++ is necessary for compiling the backend LibCacheSim repository
4. pybind11 (this is both a python package, and a seperate linux package)

### DataSets
1. [cache_dataset](https://github.com/cacheMon/cache_dataset)
    - A large list of already parsed traces, all in the same format supported by the python binding described up above
