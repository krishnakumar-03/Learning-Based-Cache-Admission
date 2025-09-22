This is a demo example of implementing a basic toy-example showing how to create a custom cache admission policy and run it infront of a generic LRU cache.

This utilizes the `PluginAdmissioner` feature I added to this library to implement a cache admission policy which randomly admits 10% of the data (in other words, only 10% of the data ever enters the cache, hence we should expect to see a ~10% admit rate).

Run as follows:
```bash
docker build -t custom_admissioner_demo .
docker run --rm custom_admissioner_demo
```
