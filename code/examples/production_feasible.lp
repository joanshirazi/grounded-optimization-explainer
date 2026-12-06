\ Grounded explainer demonstration: continuous feasible LP
Minimize
 total_cost: 3 production_a + 2 production_b
Subject To
 demand: production_a + 2 production_b >= 6
 capacity: production_a + production_b <= 5
 balance: production_a - production_b = 0
Bounds
 0 <= production_a <= 10
 0 <= production_b <= 10
End
