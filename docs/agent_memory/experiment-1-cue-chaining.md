---
name: experiment-1-cue-chaining
description: MemDreamer 실험 1은 pymdp 단서 연쇄 과제로 정했다 (2027-01-01); T-maze 두 종류는 쓰지 않는다
metadata:
  type: project
---

2027-01-01에 사용자가 실험 1의 과제를 pymdp의 단서 연쇄(`CueChainingEnv`, 레포의 `--env cuechain`)로 정했다. 조건은 제안(정보이득 켬), 보너스 끔, GRU 월드모델(우리 코드), 시드 5개, 10만 스텝.

쓰지 않기로 한 것:
- Ni 외(NeurIPS 2023)의 T-Maze: 내가 이름만 보고 잘못 고른 과제. 복도 관측이 전부 같고 벌점이 스텝당 1/길이라 우리 모델이 무작위 수준에 머물렀다.
- 능동추론의 T-maze (Friston 2015, pymdp `TMaze`): 칸이 4~5개라 탐색할 것이 없고, 환경 규칙을 아는 계획 에이전트끼리 비교하는 과제다.

**Why:** 사용자의 목적은 "탐색에 대한 내재보상을 주니까 미로에서 월드모델보다 유리하다"를 보이는 것이다. 단서 연쇄는 단서를 찾아야 보상 위치를 아는 35칸 미로라 이 목적에 맞는다.

**How to apply:** 실험 1 이야기가 나오면 단서 연쇄를 전제로 한다. 실험 2(CIG 논문의 MiniGrid)는 그대로다. 설계서 v2에 반영돼 있다 ([[experiment-design-standards]]에 링크). 이 과제의 보상·종료 규칙은 pymdp 원본에 없는 덧붙임이고, 발표된 비교 수치가 없다는 점을 결과를 말할 때 함께 밝힌다. 과제를 또 바꿀 때는 [[investigate-before-building]].
