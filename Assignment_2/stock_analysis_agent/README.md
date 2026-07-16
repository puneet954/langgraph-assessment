# Stock Market Analysis Agent (LangGraph)

A small LangGraph agent that takes a stock ticker, pulls 60 days of price
history from Yahoo Finance via `yfinance`, computes SMA(10), SMA(20), and
RSI(14), and returns a BUY / HOLD / SELL recommendation with a formatted
report.

## Folder structure

```
stock_analysis_agent/
├── agent/
│   ├── __init__.py        # exposes build_graph() and analyze_stock()
│   ├── state.py            # AgentState TypedDict (shared graph state)
│   ├── indicators.py       # SMA / RSI math, pure functions
│   ├── nodes.py             # one function per graph node
│   └── graph.py              # wires nodes together + conditional error routing
├── notebook/
│   └── demo.ipynb          # end-to-end demonstration
├── requirements.txt
└── README.md
```

## Architecture

```
START
  |
  v
validate_input --(bad ticker format)--> error_handler --> END
  |(ok)
  v
fetch_data --(no data / network error)--> error_handler --> END
  |(ok)
  v
calculate_indicators --(insufficient history)--> error_handler --> END
  |(ok)
  v
generate_recommendation
  |
  v
format_report
  |
  v
END
```

Every data-fetching / calculation node sets `state["status"]` to `"ok"` or
`"error"` instead of raising. A single conditional-edge function
(`_route_on_status`) inspects that flag after each risky node and routes to
one shared `error_handler` node, so all failure formatting lives in one
place instead of being duplicated per node.

## Recommendation logic

The agent uses a small, transparent point-scoring model (see
`generate_recommendation_node` in `agent/nodes.py` for the exact code):

| Signal | Condition | Points |
|---|---|---|
| Trend | SMA10 > SMA20 | +1 |
| Trend | SMA10 < SMA20 | -1 |
| Crossover | SMA10 just crossed above SMA20 (golden cross) | +1 |
| Crossover | SMA10 just crossed below SMA20 (death cross) | -1 |
| Momentum | RSI14 < 30 (oversold) | +1 |
| Momentum | RSI14 > 70 (overbought) | -1 |

```
score >= 2   -> BUY
score <= -2  -> SELL
otherwise    -> HOLD
```

Every contributing reason is included in the final report so the
recommendation is explainable, not a black box.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```python
from agent import analyze_stock

result = analyze_stock("AAPL")
print(result["report"])
```

Or run the graph directly:

```python
from agent.graph import build_graph

app = build_graph()
result = app.invoke({"ticker": "MSFT", "period_days": 60, "status": "pending"})
print(result["report"])
```

See `notebook/demo.ipynb` for a full walkthrough, including error-handling
examples (invalid ticker, malformed symbol).

## Error handling

The agent gracefully handles:
- **Invalid ticker format** (caught before any network call, in `validate_input`)
- **Ticker not found / delisted** (empty history from `yfinance`)
- **Network/connection failures** (wrapped exception with a friendly message)
- **Insufficient history** (fewer than 20 trading days, not enough for SMA20/RSI14)

In every case the graph still terminates cleanly and returns a formatted
`report` string explaining what went wrong and what to try next — it never
raises an unhandled exception to the caller.

## Note on network access

`yfinance` needs outbound access to `query1/query2.finance.yahoo.com`. If
you're running this inside a sandboxed environment with restricted egress,
make sure that host is allow-listed, otherwise `fetch_data_node` will
correctly catch the failure and return a "network error" report rather than
crashing.
