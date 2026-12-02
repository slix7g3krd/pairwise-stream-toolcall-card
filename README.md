# pairwise-stream-toolcall-card

## 领域

应用开发

## 主题

流式工具调用卡片

## 说明

卡片按调用标识更新、结果按请求归属、取消按终态锁定。

## 目录

- `ai/__init__.py`
- `ai/toolcall.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_toolcall.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
