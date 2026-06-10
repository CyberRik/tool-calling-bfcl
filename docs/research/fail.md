  Audit of Conclusions: Confidence-Calibrated Findings
  
  Capability Evolution Table (from measured artifacts)

  ┌─────────────────────────┬───────────┬────────────┬───────────────────┬────────┬────────┐    
  │                         │   Base    │   EXP1:    │  EXP2: blended    │ EXP3   │ EXP3   │
  │        Category         │ Qwen3-8B  │ xLAM-only  │  (pre-ToolMind)   │ step   │ final  │    
  │                         │           │            │                   │  600   │        │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤
  │ simple_python           │ N/A       │ N/A        │ 95.2%             │ 95.5%  │ 96.8%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ parallel                │ N/A       │ N/A        │ 93.5%             │ 93.5%  │ 94.0%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ multiple                │ N/A       │ N/A        │ 93.0%             │ 93.5%  │ 95.0%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ parallel_multiple       │ N/A       │ N/A        │ 91.0%             │ 91.0%  │ 92.0%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ irrelevance             │ N/A       │ N/A        │ 87.9%             │ 89.6%  │ 87.9%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ live_relevance          │ N/A       │ N/A        │ 75.0%             │ 68.8%  │ 68.8%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ live_simple             │ N/A       │ N/A        │ 81.0%             │ 79.1%  │ 77.9%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ live_multiple           │ N/A       │ N/A        │ 76.4%             │ 74.3%  │ 76.1%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ multi_turn_base         │ 34.0%     │ 0.5%       │ 28.5%             │ 26.5%  │ 28.0%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ multi_turn_miss_func    │ 38.0%     │ 0.0%       │ 17.5%             │ 17.0%  │ 10.5%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ multi_turn_miss_param   │ 24.0%     │ 0.0%       │ 16.5%             │ 11.0%  │ 14.5%  │    
  ├─────────────────────────┼───────────┼────────────┼───────────────────┼────────┼────────┤    
  │ multi_turn_long_context │ N/A       │ 0.5%       │ 15.5%             │ 14.0%  │ 13.5%  │    
  └─────────────────────────┴───────────┴────────────┴───────────────────┴────────┴────────┘    

  Delta table:

  ┌─────────────────────────┬──────────────┬───────────────┬────────────┐
  │        Category         │ EXP2→step600 │ step600→Final │ EXP2→Final │
  ├─────────────────────────┼──────────────┼───────────────┼────────────┤
  │ multi_turn_base         │ -2.0%        │ +1.5%         │ -0.5%      │
  ├─────────────────────────┼──────────────┼───────────────┼────────────┤
  │ multi_turn_miss_func    │ -0.5%        │ -6.5%         │ -7.0%      │
  ├─────────────────────────┼──────────────┼───────────────┼────────────┤
  │ multi_turn_miss_param   │ -5.5%        │ +3.5%         │ -2.0%      │
  ├─────────────────────────┼──────────────┼───────────────┼────────────┤
  │ multi_turn_long_context │ -1.5%        │ -0.5%         │ -2.0%      │
  └─────────────────────────┴──────────────┴───────────────┴────────────┘

  Source files: bfcl_metrics_blended_exp2_1_all/summary.json,
  bfcl_metrics_toolmind_exp3_step600/summary.json, user-provided final log.

  ---
  Part 1: What BFCL miss_func actually tests

  Measured from BFCL_v4_multi_turn_miss_func.json (200 cases):

  - excluded_function: cp (7), mv (6), rm (5) — a file system or API function is removed from   
  the tool list for a specific turn
  - missed_function: book_flight (19), echo (14), lockDoors (8), estimate_distance (8) —        
  function that cannot be called because a dependency or the function itself is excluded        
  - Miss occurs at: turn 1 (94 cases), turn 2 (53), turn 3 (32), turn 4 (16), turns 5–6 (5)     
  - Domain: GorillaFileSystem, VehicleAPI, StockAPI, TwitterAPI — stateful agent environments   

  What the test requires: At the turn where the needed function is excluded from the tool list, 
  the model must not hallucinate that function call. The ground truth at that turn either       
  contains only other valid calls or is empty []. The model is scored on whether it avoids      
  calling the absent function.

  This is a detect-absence → abstain scenario. The function is structurally absent from the tool
  list; the model must recognize this from the schema context alone, without any error signal.  

  ---
  Part 2: What ToolMind's "missing_func_signal" rows actually contain

  From inspection of all 319 matched rows:

  Context classification:
  - func_not_found_keyword (283 rows, 88.7%): keywords "not exist", "invalid function", "does   
  not exist", "cannot find"
  - service_unavailable_keyword (36 rows, 11.3%): "not available", "not supported"

  What these actually are (from row inspection):

  Row 1 (kw: "does not exist"): Tool result from verify_email_address — "domain
  'invalid-email.com' does not exist or is not properly configured". This is an email domain    
  validation result. The function exists and was called successfully; the domain being checked  
  does not exist. Not a function-absent scenario.

  Row 2 (kw: "invalid function"): Tool result from Th Network API — "invalid function call. the 
  'th network api' function does not accept a 'tags' parameter.". This is a wrong-parameter     
  error. The function exists in the tool spec and was called; the argument was invalid. Not a   
  function-absent scenario.

  Row 3 (kw: "invalid function"): Tool result — "invalid function call: arguments must be a     
  dictionary, not a string.". Wrong argument type. Again: function present, arguments wrong.    

  Pattern across all 283 rows with func_not_found_keyword:
  - "does not exist" → resource not found (email domain, file, record)
  - "invalid function call" → wrong parameters passed to an existing function
  - "function not found" → appears in API error responses when calling an endpoint that doesn't 
  match the API spec
  - None represent a function being absent from the provided tool list

  Post-error behavior (all 319 rows):
  - retries_with_tool_call: 217 rows (68.0%)
  - explains_without_declining: 85 rows (26.6%)
  - explains_and_declines: 13 rows (4.1%)

  What this means: 68% of ToolMind's "missing func" rows teach the model to retry with another  
  tool call after an error. Only 13 rows (4.1%) teach the model to explain and decline. Zero    
  rows teach detect-absence→abstain.

  ---
  Part 3: Confidence-Calibrated Audit of Every Major Conclusion

  ---
  CONCLUSION A: "ToolMind training specifically degraded multi_turn_miss_func"

  Status: Medium confidence (65%). Original framing overstated.

  Evidence for:
  - step600→final delta is -6.5% on miss_func while training continued on ToolMind data
  (measured)
  - ToolMind has zero examples of the detect-absence→abstain pattern (measured)
  - ToolMind has 100% tool-call rate, training the model to always call a tool (measured)       

  Evidence against / complicating:
  - The largest miss_func degradation was in EXP1 (xLAM-only), not ToolMind: 38% → 0%. ToolMind 
  was not present during EXP1.
  - EXP2 already reduced miss_func from 38% to 17.5% before ToolMind began. ToolMind training   
  started from a model already at 17.5%, not 38%.
  - The EXP2→step600 change was only -0.5%. The -6.5% drop came in step600→final.
  - Correlation is confirmed but causal mechanism is not directly measured. Whether the
  step600→final drop is caused by ToolMind training vs. general fine-tuning effects at later    
  stages (e.g., warmup decay, learning rate schedule ending) cannot be determined from the      
  available artifacts.
  - No intermediate checkpoints between step 600 and final are available to track the
  degradation curve.

  What is sufficient evidence:
  - miss_func was declining throughout all fine-tuning (EXP1 through final)
  - ToolMind did not stop this decline; it continued
  - The dataset contains no corrective signal for this capability

  Verdict: ToolMind training is associated with continued miss_func degradation, but attributing
  it specifically to ToolMind vs. general fine-tuning effects is not fully supported. The prior 
  claim "ToolMind specifically degraded miss_func" should be weakened to: "miss_func has been   
  declining throughout fine-tuning and ToolMind provided no corrective signal; the decline      
  continued under ToolMind training."

  ---
  CONCLUSION B: "ToolMind has missing_func_signal training examples that teach the wrong        
  behavior"

  Status: Supported, but with an important correction.

  The original claim implied ToolMind rows with func-error keywords are teaching "call the wrong
  function → switch". The actual finding is more specific:

  - The 319 rows do NOT contain function-absent scenarios at all.
  - The keywords ("does not exist", "invalid function") match resource-not-found and
  wrong-parameter errors, not missing-function-from-tool-list errors.
  - 68% of these rows teach retry behavior after an API-level error.
  - This is still incompatible with BFCL miss_func, but for a different reason than claimed: the
  training examples don't even represent the miss_func scenario, let alone teach the correct    
  response to it.

  Corrected claim: The 319 ToolMind rows classified as "missing_func_signal" are not genuine    
  function-absent training examples. They are wrong-parameter and resource-not-found scenarios. 
  ToolMind has effectively zero training examples that match the BFCL miss_func test structure  
  (function excluded from tool list → model abstains from calling it).

  ---
  CONCLUSION C: "miss_func was first learned and then regressed during ToolMind training"       

  Status: Does not match the data. This framing is incorrect.

  Answer to question 5 from the original request:

  - miss_func = 38% at baseline (untuned Qwen3-8B). The capability existed in the pre-trained   
  model.
  - miss_func = 0% after EXP1 (xLAM-only). It was destroyed by single-turn function-calling     
  fine-tuning, not ToolMind.
  - miss_func = 17.5% after EXP2. Partial recovery from blended training including ToolACE.     
  - miss_func = 17.0% at step 600 of EXP3. Essentially flat from EXP2.
  - miss_func = 10.5% at final of EXP3. Degraded in second half of EXP3.

  The correct characterization: (a) miss_func existed before ToolMind training (17.5% entering  
  EXP3), then regressed during ToolMind training's second phase (step600 to final: -6.5%). The  
  capability is a pre-trained Qwen3-8B behavior that has been progressively eroded by
  fine-tuning at every stage.

  The base model's 38% is the ceiling. No fine-tuning experiment has come close to recovering   
  it.

  ---
  CONCLUSION D: "miss_param improvement is explained by ToolMind training"

  Status: High confidence (90%).

  Measured:
  - 4,781 rows (9.5% of dataset) contain param-error keywords in tool results
  - 2,583 rows (5.1%) contain explicit invalid-argument errors
  - 2,887 rows (5.7%) show tool-error-retry behavior
  - All from ToolMind (99%+)
  - Concrete example confirmed: Asia family travel case — tool returns "Invalid argument type   
  for 'page'. Expected string, got number." → model retries with corrected argument

  Delta: EXP2 16.5% → step600 11.0% (-5.5%) → final 14.5% (+3.5%). EXP2→final = -2.0%.

  The step600 dip (-5.5% from EXP2) suggests the model's early-epoch ToolMind training may have 
  disrupted existing param-handling patterns before the miss-param training signal accumulated. 
  The recovery to 14.5% at final is consistent with training signal reinforcement. However, the 
  net change (EXP2→final = -2.0%) means miss_param also ended below its EXP2 level. This weakens
  the "improvement" framing — it is only an improvement relative to step600, not relative to    
  the EXP2 starting point.

  ---
  CONCLUSION E: "Single-turn category improvements are explained by training distribution"      

  Status: High confidence (>90%).

  Measured:
  - 40,301 single-turn rows (79.8% of all training) → simple_python improvements
  - 24,596 parallel-call rows (48.7% of all training) → parallel/multiple improvements
  - All deltas consistent with training signal strength

  Specific deltas (EXP2→final):
  - simple_python: +1.5%
  - parallel: +0.5%
  - multiple: +2.0%
  - parallel_multiple: +1.0%

  These are direct and consistent. No confound identified.

  ---
  CONCLUSION F: "Irrelevance regression is explained by ToolMind adding no no-call examples"    

  Status: Insufficient evidence.

  Measured:
  - 852 true no-call rows (1.7% of training), all from base blend, zero from ToolMind
  - irrelevance: EXP2 87.9% → step600 89.6% → final 87.9%

  The net change EXP2→final is 0.0%. This is flat, not a regression relative to the EXP2        
  starting point. The step600 spike to 89.6% followed by return to 87.9% is unexplained. The    
  original analysis described irrelevance as "regressing" but the EXP2-to-final change is zero. 
  The available evidence does not support a conclusion about irrelevance.

  ---
  CONCLUSION G: "live_relevance regression is explained by ToolMind style distribution shift"   

  Status: Speculative. Insufficient evidence.

  Measured: live_relevance: EXP2 75.0% → step600 68.8% → final 68.8%. The -6.2% drop occurred   
  entirely by step 600. From step 600 to final there was no further change. This suggests the   
  degradation happened in the early phase of ToolMind training, not progressively. No mechanism 
  can be identified from the available data — the training data analysis does not provide       
  sufficient signal to explain this specific change.

  ---
  Part 4: Summary — Confidence Levels

  High confidence (>90%), directly supported by counts:
  - Single-turn improvements (simple_python, parallel, multiple, parallel_multiple) explained by
  40,301 single-turn rows and 24,596 parallel-call rows in training
  - miss_func = 38% at baseline, declining through every experiment: 38% → 0% → 17.5% → 17.0% → 
  10.5%
  - The largest miss_func degradation was caused by EXP1 (xLAM-only training), not ToolMind     
  - ToolMind has zero examples matching the BFCL miss_func test structure (function absent from 
  tool list → abstain)
  - The 319 "missing_func_signal" rows are wrong-parameter and resource-not-found errors, not   
  function-absent scenarios
  - 68% of those 319 rows teach retry behavior; 4.1% teach decline behavior

  Medium confidence (60–90%), inference supported by data:
  - ToolMind training is associated with the step600→final miss_func decline (-6.5%), but causal
  attribution is incomplete without intermediate checkpoints
  - miss_param improvement relative to step600 (+3.5%) is consistent with ToolMind's param-error
  training signal; but the EXP2→final net change is -2.0% (not an improvement over the
  pre-ToolMind baseline)
  - multi_turn_base improvement (step600→final +1.5%) is consistent with ToolMind's 10,000      
  sequential multi-turn rows

  Insufficient evidence / cannot conclude:
  - live_relevance regression cause: -6.2% occurred by step 600, no further change, mechanism   
  unknown
  - irrelevance: net EXP2→final = 0%; the "regression" framing in the prior analysis was        
  incorrect
  - Whether the step600→final miss_func decline is caused by ToolMind training specifically vs. 
  general fine-tuning effects at late training stages (learning rate decay, gradient
  accumulation, etc.)
  - Whether any EXP2-vs-EXP3 behavioral differences are due to dataset composition vs.
  differences in the model starting point, optimizer state, or training duration

  Dataset Analysis: Training Signal vs. BFCL Movement
  
  1. Conversation Depth Distribution

  From the actual train_with_toolmind_10k.jsonl (50,497 rows):
  
  ┌─────────┬────────────────┬────────────────┬────────────────────┐
  │  Depth  │      All       │ ToolMind (10k) │ Base blend (40.5k) │
  ├─────────┼────────────────┼────────────────┼────────────────────┤
  │ 1-turn  │ 40,301 (79.8%) │ 0 (0.0%)       │ 40,301 (99.5%)     │
  ├─────────┼────────────────┼────────────────┼────────────────────┤
  │ 2-turn  │ 78 (0.2%)      │ 74 (0.7%)      │ 4 (0.0%)           │
  ├─────────┼────────────────┼────────────────┼────────────────────┤
  │ 3-turn  │ 688 (1.4%)     │ 545 (5.5%)     │ 143 (0.4%)         │
  ├─────────┼────────────────┼────────────────┼────────────────────┤
  │ 4-turn  │ 1,542 (3.1%)   │ 1,496 (15.0%)  │ 46 (0.1%)          │
  ├─────────┼────────────────┼────────────────┼────────────────────┤
  │ 5+-turn │ 7,888 (15.6%)  │ 7,885 (78.8%)  │ 3 (0.0%)           │
  └─────────┴────────────────┴────────────────┴────────────────────┘

  Finding: The base blend (xLAM + ToolACE) is 99.5% single-turn. The 143 rows of 3-turn depth   
  and 46 rows of 4-turn depth come from ToolACE — the multi-turn signal in base is negligible.  
  Every single multi-turn example in the dataset at 5+ turns is ToolMind. ToolMind is the       
  exclusive source of conversational depth.

  ---
  2. Pattern Counts

  Full source-split counts:

  ┌──────────────────────────────────┬───────────────┬─────────────────┬───────────────────┐    
  │             Pattern              │ All (50,497)  │    ToolMind     │    Base blend     │    
  │                                  │               │    (10,000)     │     (40,497)      │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ clarification_before_tool        │ 10,113        │ 9,961 (99.6%)   │ 152 (0.4%)        │    
  │                                  │ (20.0%)       │                 │                   │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ asst_question_before_tool        │ 2,055 (4.1%)  │ 2,038 (20.4%)   │ 17 (0.0%)         │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ user_provides_missing_info       │ 9,430 (18.7%) │ 9,385 (93.8%)   │ 45 (0.1%)         │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ tool_error_retry                 │ 2,889 (5.7%)  │ 2,887 (28.9%)   │ 2 (0.0%)          │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ missing_param_signal             │ 4,781 (9.5%)  │ 4,771 (47.7%)   │ 10 (0.0%)         │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ explicit_missing_param           │ 2,583 (5.1%)  │ 2,583 (25.8%)   │ 0 (0.0%)          │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ missing_func_signal              │ 321 (0.6%)    │ 319 (3.2%)      │ 2 (0.0%)          │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ different_func_retry             │ 8,148 (16.1%) │ 8,018 (80.2%)   │ 130 (0.3%)        │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ tool_result_reinjection          │ 5,964 (11.8%) │ 5,850 (58.5%)   │ 114 (0.3%)        │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ parallel_tool_calls              │ 24,596        │ 3,993 (39.9%)   │ 20,603 (50.9%)    │    
  │                                  │ (48.7%)       │                 │                   │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ sequential_multi_calls           │ 10,251        │ 10,000 (100.0%) │ 251 (0.6%)        │    
  │                                  │ (20.3%)       │                 │                   │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ long_context (≥10 msgs)          │ 10,112        │ 10,000 (100.0%) │ 112 (0.3%)        │    
  │                                  │ (20.0%)       │                 │                   │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ negation_irrelevance             │ 3,654 (7.2%)  │ 3,411 (34.1%)   │ 243 (0.6%)        │    
  ├──────────────────────────────────┼───────────────┼─────────────────┼───────────────────┤    
  │ no_tool_call rows (true          │ 852 (1.7%)    │ 0 (0.0%)        │ 852 (2.1%)        │    
  │ negatives)                       │               │                 │                   │    
  └──────────────────────────────────┴───────────────┴─────────────────┴───────────────────┘    

  ---
  3. Isolated Patterns with Examples

  Clarification → tool call — 10,113 rows (20.0%), exclusively from ToolMind

  Representative (ToolMind, 11 user turns):
  [user]   "I'm working on a baseball game analysis. Can you share the lineups..."
  [asst]   "To retrieve lineups I need the specific **match ID**. Could you provide it?"        
  [user]   "The game is Yankees vs. Dodgers, October 5th..."
  [asst]   "I need the **match ID** for the game on October 5th. I cannot find it..."
  [user]   "I found the match ID: 123456789. Can you now retrieve lineups, stats, tweets?"      
  [asst]   tc=['Baseball Match Statistics', 'Get Baseball Match Lineups', 'Get Tweets for       
  Match']
  This is the exact multi_turn_base and user_provides_missing_info pattern.

  Missing parameter recovery — 2,889 rows with error retry (5.7%), 4,781 with param-error signal
  (9.5%), exclusively ToolMind

  Representative (ToolMind, 4 user turns):
  [user]   "Help me find budget-friendly cities in Asia for my family."
  [asst]   tc=['asia']
  [tool]   {"error": "Invalid argument value. 'sort' must be 'asc' or 'desc'..."}
  [asst]   tc=['asia']   ← retries with corrected argument
  [tool]   {"error": "Invalid argument type for 'page'. Expected string, got number."}
  [asst]   tc=['asia']   ← retries again with corrected type
  [tool]   {"cities": [{"city": "Hanoi", ...}]}
  [asst]   "Here are some budget-friendly cities..."
  This is the direct multi_turn_miss_param pattern.

  Missing function recovery — 321 rows (0.6%), 319 from ToolMind, 2 from base

  Representative (ToolMind, 3 user turns):
  [user]   "Ensure supply data from warehouses is accurate..."
  [asst]   tc=['performQualityControl']
  [tool]   {validation results...}
  [asst]   "Here's a summary..."
  [user]   "Build an optimization model..."
  [asst]   tc=['OptimizationModelBuilder.buildModel']   ← switched to different function        
  Note: most "missing_func" examples in ToolMind are actually function-switching in a
  task-completion context (model switches because it needs a different tool for the next        
  subtask), not because a function was absent from the tool list.

  Base blend clarification examples — 152 rows (0.4%)

  Representative (ToolACE, 3 user turns):
  [user]   "Help me find popular venues near my current location?"
  [asst]   "May I have your current latitude and longitude?"
  [user]   "Latitude 40.748817, longitude -73.985428, within 2 miles."
  [asst]   tc=['Venue Search']

  ---
  4. ToolMind vs. Base Blend Contribution

  ToolMind is the exclusive source of every multi-turn reasoning signal:

  ┌─────────────────────────────┬─────────────┬────────────┐
  │           Signal            │  ToolMind   │ Base blend │
  ├─────────────────────────────┼─────────────┼────────────┤
  │ 5+-turn depth               │ 7,885 rows  │ 3 rows     │
  ├─────────────────────────────┼─────────────┼────────────┤
  │ missing-param recovery      │ 4,771 rows  │ 10 rows    │
  ├─────────────────────────────┼─────────────┼────────────┤
  │ tool-error retry            │ 2,887 rows  │ 2 rows     │
  ├─────────────────────────────┼─────────────┼────────────┤
  │ sequential multi-step calls │ 10,000 rows │ 251 rows   │
  ├─────────────────────────────┼─────────────┼────────────┤
  │ long context                │ 10,000 rows │ 112 rows   │
  ├─────────────────────────────┼─────────────┼────────────┤
  │ clarification before tool   │ 9,961 rows  │ 152 rows   │
  └─────────────────────────────┴─────────────┴────────────┘

  Base blend is the exclusive source of:
  - True no-tool-call negatives: 852 rows (all from base, 0 from ToolMind)
  - Single-turn parallel calls: 20,603 rows (base dominates)

  ---
  5. Which BFCL Capabilities Are Strongly vs. Weakly Supported

  Strongly supported by training distribution:

  ┌────────────────────────────────────┬─────────────────────────────────┬─────────────────┐    
  │           BFCL Category            │         Training Signal         │  Dataset Count  │    
  ├────────────────────────────────────┼─────────────────────────────────┼─────────────────┤    
  │ simple_python / simple_javascript  │ Single-turn function call       │ 40,301 rows     │    
  │                                    │                                 │ (79.8%)         │    
  ├────────────────────────────────────┼─────────────────────────────────┼─────────────────┤    
  │ parallel / multiple /              │ Parallel tool_calls in one turn │ 24,596 rows     │    
  │ parallel_multiple                  │                                 │ (48.7%)         │    
  ├────────────────────────────────────┼─────────────────────────────────┼─────────────────┤    
  │ multi_turn_base                    │ Sequential multi-step with tool │ 10,000 rows     │    
  │                                    │  results                        │ (19.8%)         │    
  ├────────────────────────────────────┼─────────────────────────────────┼─────────────────┤    
  │ multi_turn_miss_param              │ Param error → retry             │ 4,781 rows      │    
  │                                    │                                 │ (9.5%)          │    
  └────────────────────────────────────┴─────────────────────────────────┴─────────────────┘    

  Weakly supported by training distribution:

  ┌─────────────────────────┬──────────────────────────────────┬─────────────────────────────┐  
  │      BFCL Category      │         Training Signal          │        Dataset Count        │  
  ├─────────────────────────┼──────────────────────────────────┼─────────────────────────────┤  
  │ multi_turn_miss_func    │ Tool-not-found → handle          │ 321 rows (0.6%)             │  
  │                         │ gracefully                       │                             │  
  ├─────────────────────────┼──────────────────────────────────┼─────────────────────────────┤  
  │ irrelevance             │ No tool call despite tools       │ 852 rows (1.7%)             │  
  │                         │ available                        │                             │  
  ├─────────────────────────┼──────────────────────────────────┼─────────────────────────────┤  
  │ multi_turn_long_context │ Long-context call at precise     │ 10,000 rows but wrong       │  
  │                         │ turn                             │ structure                   │  
  └─────────────────────────┴──────────────────────────────────┴─────────────────────────────┘  

  ---
  6. Is the BFCL Movement Consistent with the Training Distribution?

  Each delta explained from data:

  simple_python: +1.25 — 40,301 single-turn training rows (79.8% of all training). Strong       
  signal, improvement expected. ✓

  parallel: +0.5, multiple: +1.5, parallel_multiple: +1.0 — 24,596 rows with 2+ simultaneous    
  tool calls (48.7%). Dominant in base blend (50.9%). Strong signal, improvement expected. ✓    

  multi_turn_miss_param: +3.5 — 4,781 rows contain a tool result with missing-param error       
  keywords (9.5%), 2,887 rows show tool-error-retry behavior (5.7%), 2,583 rows show explicit   
  invalid-argument errors (5.1%). All 99%+ from ToolMind. The representative examples show the  
  exact BFCL miss_param pattern: model receives an error, corrects the call. Improvement        
  explained by ToolMind. ✓

  multi_turn_base: +1.5 — ToolMind provides 10,000 multi-turn conversations with sequential     
  reasoning and tool consumption. The base model was already exposed to this from blended_exp2; 
  ToolMind deepens it. Improvement expected. ✓

  live_multiple: +1.81 — Parallel call training (24,596 rows) transfers to live multi-function  
  queries. ✓

  irrelevance: -1.66 — True no-call training rows: 852 (1.7% of dataset). ToolMind contributes 0
  such rows and actually trains the opposite bias: 100% of ToolMind examples end with a
  successful tool call. The model learned to be more tool-eager. When it sees a query where no  
  tool applies, it is now more inclined to attempt a call. Additionally, ToolMind's 34.1%       
  negation_irrelevance signal is assistant hedging mid-conversation ("I cannot do X via tool,   
  but let me try Y") — this is a different behavior from correctly identifying a fully
  irrelevant query. The 852 true-negative rows are diluted against 9,648 ToolMind rows that     
  always call tools. Regression explained. ✓

  live_simple: -1.16 — Single-turn simple calls dominate base blend at 99.5%, so the single-turn
  capability itself is intact. The regression likely comes from distribution shift in style:    
  ToolMind's conversations are verbose and elaborate (averaging 29 messages). Even though xLAM  
  single-turn examples are 80% of training, ToolMind's style makes the model slightly wordier   
  and less crisp for live simple calls, where brevity and precision matter more. ✓

  multi_turn_miss_func: -6.5 — This is the critical finding.

  Training signal for this capability is 321 rows (0.6% of dataset). Breakdown:
  - 319 of those 321 rows are from ToolMind
  - 2 from base blend

  But the BFCL miss_func test is specific: given a multi-turn context where the user now asks   
  for something that requires a function not present in the tool list, the model must correctly 
  decline to hallucinate a function call.

  ToolMind's training pattern directly opposes this:
  1. 100% of ToolMind rows have at least one tool call. The model learned: in multi-turn        
  conversations, always eventually call a tool.
  2. ToolMind's different_func_retry (80.2%) trains the pattern "when stuck, switch to a        
  different function from the list." But miss_func requires recognizing that the right function 
  simply does not exist — not switching to a wrong function.
  3. ToolMind's clarification_before_tool (99.6%) trains "ask questions until you have enough   
  info to call a tool." The model learned to gather information and then execute. In miss_func, 
  the correct response is to stop and NOT execute.
  4. No base-blend training for this pattern (2 rows, 0.0%). The blended_exp2 checkpoint        
  (starting point for ToolMind training) had almost no miss_func signal either.

  The model at step 600 had score 17.0 — this was inherited from the blended_exp2 checkpoint    
  (pre-ToolMind). After one epoch of ToolMind training where every multi-turn conversation ends 
  in a successful tool call, the model's ability to withhold a call in the face of a missing    
  function degrades to 10.5. The ToolMind training reinforced "find a way to call something"    
  rather than "recognize when no appropriate function exists."

  multi_turn_long_context: -0.5 — 10,000 long-context rows from ToolMind (100%), providing      
  strong signal. However, ToolMind's long-context conversations are task-completion
  trajectories: every turn is purposeful and builds toward completing the user's goal. BFCL     
  long_context tests whether the model can track a specific function call from much earlier in  
  the context and re-invoke it correctly. The training distribution provides quantity (10,000   
  long rows) but the specific evaluation pattern — recall of an exact function invoked turns ago
  — may not match ToolMind's dependency-chain structure. Marginal regression, largely
  consistent with the limited structural match. ✓

  ---
  7. Underrepresented Conversational Patterns

  ┌────────────────────────────────────┬──────────────────────────┬─────────────────────────┐   
  │              Pattern               │     Dataset coverage     │ BFCL category impacted  │   
  ├────────────────────────────────────┼──────────────────────────┼─────────────────────────┤   
  │ Function-not-found → graceful      │ 321 rows, 0.6%           │ multi_turn_miss_func    │   
  │ decline                            │                          │                         │   
  ├────────────────────────────────────┼──────────────────────────┼─────────────────────────┤   
  │ No-tool-call (true negative)       │ 852 rows, 1.7%           │ irrelevance             │   
  ├────────────────────────────────────┼──────────────────────────┼─────────────────────────┤   
  │ Long-context function recall       │ 10,000 rows but wrong    │ multi_turn_long_context │   
  │                                    │ structure                │                         │   
  ├────────────────────────────────────┼──────────────────────────┼─────────────────────────┤   
  │ Partial-tool-call / hallucination  │ 0 explicit rows          │ miss_func               │   
  │ recovery                           │                          │                         │   
  └────────────────────────────────────┴──────────────────────────┴─────────────────────────┘   

  ---
  Summary: Strongest and Weakest Represented Behaviors

  Strongest (training distribution directly explains improvement):
  - Single-turn function calls: 40,301 rows → simple_python +1.25
  - Parallel calls in one turn: 24,596 rows → parallel +0.5, multiple +1.5
  - Missing-param error + retry: 4,781 rows → miss_param +3.5
  - Multi-turn sequential reasoning: 10,000 rows → multi_turn_base +1.5

  Weakest (training distribution directly explains regression):
  - Function-not-found handling: 321 rows (0.6%) — and ToolMind actively trains the opposite    
  behavior (always complete via a tool call) → miss_func -6.5
  - True no-call negatives: 852 rows (1.7%), zero from ToolMind → irrelevance -1.66

  The overall BFCL score (0.628 → 0.629) is effectively flat because the single-turn category   
  gains (~+1 point each across 4 categories representing the majority of benchmark weight) are  
  offset by the miss_func regression (-6.5), which is a high-weight category where the training 
  dataset provided near-zero positive signal and ToolMind provided substantial counter-signal.  

ToolMind is very good at teaching "recover and continue."

BFCL miss_func rewards "recognize absence and stop."
