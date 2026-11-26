# data-qd-243 · 事务幂等计数入口

生产者调用 `Intake(path).apply(token, counter, delta)` 追加计数变化。
计数更新与原始回执在同一个 SQLite 写事务提交。调用成功但生产者没收到回执时，
用同一 token、计数器和增量重试会返回第一次提交后的数值，而非当前数值。
同 token 改任一输入抛 `KeyConflict`，不改计数。不同连接也遵循同一规则。

Python 3.9+（SQLite 3.24+），仅标准库。数据库文件由本组件拥有，计数使用有符号
64 位整数，溢出不产生回执。没有过期或容量保留策略，不能将不同数据库间的副作用
纳入一次提交。调用方负责同库 token 唯一性及重试 `SQLITE_BUSY`。
演示使用临时数据库和自制请求。

```sh
python3 -m unittest -v
python3 demo.py
```

预期 `replayed receipt=7; current total=12; changed retry rejected`。
