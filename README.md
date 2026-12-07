# DDP Doctor · 分散式訓練醫生

*Han Yu (Heidi) Wang · December 7, 2026 · 王涵宇 · 2026年12月7日*

**English** · [中文](#中文)

Big AI models are trained by many computers at once, each working on part of
the data and sharing what it learned after every step. When that teamwork goes
wrong, the bugs are sneaky: the job may freeze, crash, or quietly learn the
wrong thing. DDP Doctor finds those bugs, explains them in plain words, fixes
them and proves the fix. The full code is in a private repository; this page
shows only what it does, the results and the limits.

![Four ranks training together](images/ranks.png)

## What it does

- Runs real distributed training: **4 separate processes** sharing gradients
  over `torch.distributed`.
- **Flight recorder:** each process logs every shared step it calls, in order.
  When a job freezes or crashes, the doctor lines up the four logs and points
  to the exact process, step and call that went off script.
- **Watchdog:** a frozen job is stopped after 12 seconds and reported, not left
  waiting forever.
- **Checks:** Does every process read different data? Do they all start from
  the same weights? Do they stay identical? Does the 4-process result match one
  big single process (to 0.00000006)? Did the job finish?
- **Fix until green:** it finds the responsible commit, reverts it, re-runs,
  and repeats until every check passes.

## Results: 6 of 6 planted bugs found, no false blames

| Bug | The doctor's explanation |
|---|---|
| Gradients summed, never averaged | "The first update is exactly **4.00×** the single-process update = world size 4" |
| A new parameter left out of the sync list | "Only '2.bias' splits into 4 different copies after step 1; every other parameter stays identical" |
| Every process reads the same data | "The effective batch is 8, not 32" (found without launching anything) |
| Processes start from different weights | "Replicas start from different weights" (found without launching anything) |
| One process runs one step fewer | Job froze. "Rank 3 never issued call #28; ranks 0, 1, 2 are waiting at step 7" |
| An extra shared call on one process only | Job crashed. "Rank 0 called all_reduce('loss') at step 3 as call #12, while the others called something else" |

When two bugs overlapped, it fixed one, saw a check still failing, searched
again and found the second.

![Launches used per investigation](images/cost.png)

8 of 8 tests pass.

## Limits

- 4 processes on one CPU machine, not GPUs across many machines. The bug types
  are real, but the speed differs, and some failure modes do too. For example,
  the mismatched call crashed here, but on GPUs it would more likely freeze.
- A small model, and gradient sharing written by hand instead of PyTorch's
  built-in version.
- I planted the bugs myself, with an answer key used only for scoring.

---

## 中文

大型AI模型是很多台電腦一起訓練的：每台負責一部分資料，每一步之後分享學到的東西。這種團隊合作出錯時，錯誤很難發現：工作可能卡住、當掉，或是悄悄學錯。DDP醫生會找出這些錯誤，用簡單的話解釋，修好它，並證明真的修好了。完整程式碼放在私人儲存庫，這一頁只說明它做什麼、結果和限制。

![四個程序一起訓練](images/ranks.png)

## 它做什麼

- 執行真正的分散式訓練：**4個獨立的程序**透過`torch.distributed`分享梯度。
- **飛行記錄器：** 每個程序都按順序記下自己呼叫的每一次共用步驟。工作卡住或當掉時，醫生把四份記錄排在一起，指出是哪個程序、哪一步、哪一次呼叫出了錯。
- **看門狗：** 卡住的工作在12秒後會被停止並回報，不會永遠等下去。
- **檢查項目：** 每個程序讀的資料都不一樣嗎？大家都從相同的權重開始嗎？有保持一模一樣嗎？4個程序的結果跟一個大程序一樣嗎（誤差0.00000006）？工作有跑完嗎？
- **修到全部通過：** 找出造成問題的提交、撤回、重跑，一直重複到每項檢查都通過。

## 結果：藏進去的6個錯誤全部找到，沒有冤枉任何一次修改

| 錯誤 | 醫生的解釋 |
|---|---|
| 梯度只加總、沒有平均 | 「第一次更新剛好是單一程序的**4.00倍**，等於程序數4」 |
| 新參數沒加進同步清單 | 「第1步之後只有'2.bias'分裂成4份不同的版本，其他參數都一模一樣」 |
| 每個程序讀到同樣的資料 | 「實際的批次大小是8，不是32」（不用啟動任何程序就找到） |
| 各程序從不同的權重開始 | 「各副本的初始權重不同」（不用啟動任何程序就找到） |
| 有一個程序少跑一步 | 工作卡住。「程序3沒有發出第28次呼叫；程序0、1、2在第7步等它」 |
| 只有一個程序多做一次共用呼叫 | 工作當掉。「程序0在第3步發出all_reduce('loss')作為第12次呼叫，其他程序呼叫的是別的東西」 |

兩個錯誤重疊時，它修好一個，發現還有檢查沒過，再找一次，找到第二個。

![每次調查使用的啟動次數](images/cost.png)

8項測試全部通過。

## 限制

- 在一台電腦的CPU上跑4個程序，不是多台機器上的GPU。錯誤種類是真的，但速度不同，有些出錯的樣子也不同。例如不一致的呼叫在這裡會當掉，在GPU上比較可能是卡住。
- 模型很小，梯度分享是自己寫的，不是PyTorch內建的版本。
- 錯誤是我自己藏的，答案只用來評分。

---

© 2026 Han Yu (Heidi) Wang 王涵宇. Text and images: CC BY 4.0 (see LICENSE). 文字與圖片採用 CC BY 4.0 授權。
