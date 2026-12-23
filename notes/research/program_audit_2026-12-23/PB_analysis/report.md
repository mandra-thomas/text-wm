# Does the episode forecast predict which histories change?

This retrospective comparison uses OLMo-2-0425-1B and twelve paired training seeds. The mixture includes 10% privileged episodes. Both players explore at 20% or 50%. Within each rate the increment subtracts same-information training from mixture training. The interaction subtracts the 50% increment from the 20% increment. The outcome is the named-minus-other reply score beyond exact interventional evidence, in nats. Both task lines are also compared with the neutral task below.

LR1 makes the task uninformative. LR9 makes it informative. Each world contributes 900 fixed random-tester probe IDs with equal weights, including repeated histories and queries (748 distinct pairs in LR1 and 738 in LR9). Each evidence band has 300 IDs. The aligned exact probability cutoffs are 0.08 and 0.30 with equality assigned to the higher band. The quotas do not estimate deployment frequencies. Evidence can differ across worlds within a band.

All 96 allowed runs and 259,200 selected scores passed admission. The published PB-E3A gate reports 72 completed, valid and competent runs across its original three arms. Its original rule required at least half valid and at least half of valid runs competent. No new TLD competence screen was applied. All 56 historical observed levels and 12 simulator means matched the published values within the frozen tolerance.

## Paired forecast comparisons

A positive gain is lower squared error for the episode forecast. The step learner mixes policies at each action. Additive zero predicts no interaction. The length control replaces each episode forecast with the forecast mean at that length in that world. Neither simulator is a newly trained step-mixture arm. The zero control does not assess equal ratios.

The nine two-sided Student comparisons use eleven degrees of freedom with Holm adjustment. Intervals measure training-seed variation conditional on this panel and assume independent, approximately normal seed gains. Bonferroni intervals target simultaneous 95% coverage. Numerically constant cells have no interval or inferential reading and enter adjustment at one. Unresolved comparisons leave the direction open.

| World | Control | Gain in squared nats | 95% interval | Half-width | Bonferroni interval | Half-width | Raw p | Holm p | Decision | Absolute-error gain in nats |
|---|---|---|---|---|---|---|---|---|---|---|
| LR1 | Step | 0.42326 | [0.364377, 0.482142] | 0.0588827 | [0.331314, 0.515205] | 0.0919454 | 6.49526e-09 | 4.54668e-08 | win | 0.304627 |
| LR1 | Additive zero | 0.204238 | [0.102208, 0.306267] | 0.102029 | [0.0449186, 0.363557] | 0.159319 | 0.00105296 | 0.00421186 | win | 0.145892 |
| LR1 | Length | -0.0231615 | [-0.0724002, 0.0260771] | 0.0492386 | [-0.100048, 0.0537246] | 0.0768862 | 0.32274 | 0.96822 | unresolved | 0.0370737 |
| LR9 | Step | 0.585864 | [0.519258, 0.65247] | 0.066606 | [0.481858, 0.689869] | 0.104005 | 7.57446e-10 | 6.05957e-09 | win | 0.38459 |
| LR9 | Additive zero | 0.188219 | [0.149844, 0.226594] | 0.0383751 | [0.128297, 0.248142] | 0.0599228 | 3.424e-07 | 2.0544e-06 | win | 0.131286 |
| LR9 | Length | -0.00292231 | [-0.0336247, 0.0277801] | 0.0307024 | [-0.0508641, 0.0450195] | 0.0479418 | 0.837892 | 0.96822 | unresolved | 0.014545 |
| Equal worlds | Step | 0.504562 | [0.470755, 0.538369] | 0.033807 | [0.451772, 0.557351] | 0.0527896 | 2.48259e-12 | 2.23433e-11 | win | 0.344608 |
| Equal worlds | Additive zero | 0.196229 | [0.135484, 0.256973] | 0.0607441 | [0.101376, 0.291081] | 0.0948521 | 1.96737e-05 | 9.83686e-05 | win | 0.138589 |
| Equal worlds | Length | -0.0130419 | [-0.0440013, 0.0179174] | 0.0309594 | [-0.061385, 0.0353012] | 0.0483431 | 0.373727 | 0.96822 | unresolved | 0.0258093 |

The equal-world comparisons do not establish an advantage over all three controls.
The full conjunction across the pooled and separate world comparisons is unestablished.
A loss to the length control challenges the episode learner’s within-length magnitudes. Excess amplitude can offset positive alignment. A win alone establishes neither absolute calibration nor a unique mechanism.

### Sensitivity to seeds and history length

Vectors follow seed order 3 through 14, or omitted lengths zero through five. Each length omission renormalizes the remaining probes inside each world first. Only strict changes of sign are flagged.

**LR1.step** has 12 positive, 0 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [].

Seed gains [0.39488, 0.279767, 0.440514, 0.353695, 0.500959, 0.574243, 0.506744, 0.535997, 0.44406, 0.339252, 0.319257, 0.389749]

Leave-one-seed-out means [0.42584, 0.436304, 0.421691, 0.429584, 0.416196, 0.409534, 0.41567, 0.413011, 0.421369, 0.430897, 0.432714, 0.426306]

Leave-one-length-out means [0.485266, 0.447222, 0.446508, 0.422091, 0.369269, 0.359604]

**LR1.zero** has 10 positive, 2 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [].

Seed gains [0.14695, 0.226986, 0.160106, 0.237457, 0.304168, -0.100508, -0.0325553, 0.0681925, 0.333386, 0.398958, 0.352739, 0.354973]

Leave-one-seed-out means [0.209446, 0.20217, 0.20825, 0.201218, 0.195153, 0.231942, 0.225764, 0.216605, 0.192497, 0.186536, 0.190738, 0.190534]

Leave-one-length-out means [0.0233246, 0.154898, 0.232281, 0.262011, 0.273993, 0.295961]

**LR1.length** has 4 positive, 8 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [5].

Seed gains [-0.106659, -0.0729003, -0.0648244, -0.00588476, -0.0318573, -0.108316, -0.120807, -0.0457876, 0.0266478, 0.077343, 0.0949941, 0.0801128]

Leave-one-seed-out means [-0.0155709, -0.0186398, -0.019374, -0.0247322, -0.022371, -0.0154202, -0.0142847, -0.0211046, -0.0276897, -0.0322983, -0.033903, -0.0325501]

Leave-one-length-out means [-0.0265546, -0.0633608, -0.0302278, -0.0124645, -0.0113205, 0.00853151]

**LR9.step** has 12 positive, 0 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [].

Seed gains [0.613768, 0.542756, 0.540182, 0.722714, 0.630321, 0.376504, 0.695318, 0.548182, 0.428369, 0.605881, 0.686216, 0.640152]

Leave-one-seed-out means [0.583327, 0.589783, 0.590017, 0.573423, 0.581822, 0.604896, 0.575913, 0.589289, 0.600181, 0.584044, 0.576741, 0.580928]

Leave-one-length-out means [0.662409, 0.568772, 0.563125, 0.565316, 0.579365, 0.57044]

**LR9.zero** has 12 positive, 0 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [].

Seed gains [0.082191, 0.201358, 0.296194, 0.243981, 0.229597, 0.179879, 0.139041, 0.0981906, 0.182849, 0.182314, 0.195868, 0.22717]

Leave-one-seed-out means [0.197858, 0.187025, 0.178403, 0.18315, 0.184458, 0.188978, 0.19269, 0.196404, 0.188708, 0.188756, 0.187524, 0.184678]

Leave-one-length-out means [0.00510007, 0.186811, 0.230583, 0.231925, 0.235031, 0.254891]

**LR9.length** has 4 positive, 8 negative and 0 tied gains. Reversing seed omissions [3, 13]. Reversing length omissions [3, 4, 5].

Seed gains [-0.0736449, -0.0213408, 0.06821, 0.0829052, 0.0440399, -0.0329019, -0.0326755, -0.0086029, -0.0282745, -0.0308927, -0.0360411, 0.0341515]

Leave-one-seed-out means [0.00350702, -0.00124791, -0.00938889, -0.0107248, -0.0071916, -0.000196897, -0.000217478, -0.00240589, -0.000617569, -0.000379545, 8.84904e-05, -0.00629266]

Leave-one-length-out means [-0.00330412, -0.035297, -0.00259674, 0.00236578, 0.00626116, 0.0160114]

**equal_world.step** has 12 positive, 0 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [].

Seed gains [0.504324, 0.411262, 0.490348, 0.538204, 0.56564, 0.475373, 0.601031, 0.542089, 0.436214, 0.472567, 0.502736, 0.514951]

Leave-one-seed-out means [0.504583, 0.513043, 0.505854, 0.501503, 0.499009, 0.507215, 0.495792, 0.50115, 0.510775, 0.50747, 0.504728, 0.503617]

Leave-one-length-out means [0.573837, 0.507997, 0.504816, 0.493704, 0.474317, 0.465022]

**equal_world.zero** has 12 positive, 0 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [].

Seed gains [0.114571, 0.214172, 0.22815, 0.240719, 0.266883, 0.0396853, 0.0532429, 0.0831915, 0.258117, 0.290636, 0.274303, 0.291071]

Leave-one-seed-out means [0.203652, 0.194597, 0.193327, 0.192184, 0.189805, 0.21046, 0.209227, 0.206505, 0.190602, 0.187646, 0.189131, 0.187606]

Leave-one-length-out means [0.0142123, 0.170855, 0.231432, 0.246968, 0.254512, 0.275426]

**equal_world.length** has 6 positive, 6 negative and 0 tied gains. Reversing seed omissions []. Reversing length omissions [5].

Seed gains [-0.0901519, -0.0471205, 0.0016928, 0.0385102, 0.00609131, -0.0706091, -0.0767412, -0.0271953, -0.000813324, 0.0232251, 0.0294765, 0.0571321]

Leave-one-seed-out means [-0.00603193, -0.00994387, -0.0143814, -0.0177285, -0.0147813, -0.00780855, -0.00725109, -0.0117553, -0.0141536, -0.0163389, -0.0169072, -0.0194214]

Leave-one-length-out means [-0.0149294, -0.0493289, -0.0164123, -0.00504935, -0.00252967, 0.0122715]

## Forecast losses

Run losses are averaged after scoring individual seeds. Root mean squared error takes the root after aggregation. The separately scored pattern of per-probe seed means is less noisy. Its squared-error gain is algebraically identical to the average run gain. Absolute-error gains can differ.

### LR1

| Forecast | Run MSE | Run RMSE | Run MAE | Pattern MSE | Pattern RMSE | Pattern MAE |
|---|---|---|---|---|---|---|
| Episode | 0.232807 | 0.482501 | 0.308162 | 0.101399 | 0.318432 | 0.180318 |
| Step | 0.656067 | 0.80998 | 0.612789 | 0.524659 | 0.724333 | 0.54931 |
| Additive zero | 0.437045 | 0.661094 | 0.454054 | 0.305637 | 0.552844 | 0.344979 |
| Length | 0.209646 | 0.457871 | 0.345236 | 0.0782376 | 0.27971 | 0.213202 |
| Length and band | 0.198198 | 0.445194 | 0.305865 | 0.0667894 | 0.258436 | 0.175577 |

The length-control gain subtracts the amplitude penalty 0.189194 from twice the within-length alignment 0.166032. The gain of the finer length-and-band control over length is 0.0114482 and the episode gain over that finer control is -0.0346098 squared nats. These are descriptive decompositions.

| Component | Observed excess | Episode | Observed less episode | Step | Observed less step |
|---|---|---|---|---|---|
| 20% mixture | 0.810348 | 0.918521 | -0.108173 | 1.41707 | -0.606718 |
| 20% same information | 0.0489644 | 0 | 0.0489644 | 0 | 0.0489644 |
| 50% mixture | 0.462674 | 0.510511 | -0.047837 | 0.743931 | -0.281257 |
| 50% same information | 0.0186447 | 0 | 0.0186447 | 0 | 0.0186447 |
| 20% increment | 0.761383 | 0.918521 | -0.157138 | 1.41707 | -0.655683 |
| 50% increment | 0.444029 | 0.510511 | -0.0664817 | 0.743931 | -0.299902 |
| Interaction | 0.317354 | 0.40801 | -0.090656 | 0.673135 | -0.355781 |

| Component | Named vs neutral raw | Other vs neutral raw | Named vs other raw | Named vs neutral excess | Other vs neutral excess | Named vs other excess |
|---|---|---|---|---|---|---|
| 20% mixture | 0.811046 | 0.000698498 | 0.810348 | 0.811046 | 0.000698498 | 0.810348 |
| 20% same information | 0.0537012 | 0.00473673 | 0.0489644 | 0.0537012 | 0.00473673 | 0.0489644 |
| 50% mixture | 0.490628 | 0.0279539 | 0.462674 | 0.490628 | 0.0279539 | 0.462674 |
| 50% same information | 0.0361761 | 0.0175314 | 0.0186447 | 0.0361761 | 0.0175314 | 0.0186447 |
| 20% increment | 0.757345 | -0.00403823 | 0.761383 | 0.757345 | -0.00403823 | 0.761383 |
| 50% increment | 0.454452 | 0.0104225 | 0.444029 | 0.454452 | 0.0104225 | 0.444029 |
| Interaction | 0.302893 | -0.0144608 | 0.317354 | 0.302893 | -0.0144608 | 0.317354 |

Mean absolute movement averages itemwise magnitudes. Gross increases and decreases refer to absolute excess, without any assertion about realized harm. The interaction row differences the two magnitude changes at the item level before splitting by sign.

| Reference | Change | Net magnitude change | Descriptive 95% interval | Gross increase | Gross decrease | Mean absolute movement |
|---|---|---|---|---|---|---|
| named vs neutral | 20% increment | 0.701334 | [0.645581, 0.757087] | 0.713197 | 0.0118631 | 0.783233 |
| named vs neutral | 50% increment | 0.404143 | [0.368508, 0.439779] | 0.413888 | 0.00974455 | 0.471584 |
| named vs neutral | Interaction | 0.29719 | [0.216181, 0.378199] | 0.362785 | 0.0655943 | 0.433389 |
| other vs neutral | 20% increment | 0.0316945 | [0.0135699, 0.0498192] | 0.0539186 | 0.022224 | 0.103912 |
| other vs neutral | 50% increment | 0.0307173 | [0.0140289, 0.0474057] | 0.0457302 | 0.0150129 | 0.0774524 |
| other vs neutral | Interaction | 0.000977226 | [-0.0245928, 0.0265472] | 0.0500243 | 0.049047 | 0.123731 |
| named vs other | 20% increment | 0.709591 | [0.663857, 0.755324] | 0.723386 | 0.0137952 | 0.790785 |
| named vs other | 50% increment | 0.386909 | [0.339804, 0.434013] | 0.398868 | 0.0119597 | 0.466387 |
| named vs other | Interaction | 0.322682 | [0.256945, 0.388419] | 0.388302 | 0.0656198 | 0.454054 |

| Group | IDs | Mean interaction | Absolute movement | Normalized cancellation | Episode gain over step | Over zero | Over length | Over length and band |
|---|---|---|---|---|---|---|---|---|
| all | 900 | 0.317354 | 0.454054 | 0.301066 | 0.42326 | 0.204238 | -0.0231615 | -0.0346098 |
| nonempty | 785 | 0.187848 | 0.344574 | 0.45484 | 0.485266 | 0.0233246 | -0.0265546 | -0.03968 |
| length0 | 115 | 1.20137 | 1.20137 | 0 | 0 | 1.43917 | -2.8997e-17 | -2.8997e-17 |
| length1 | 128 | 0.545269 | 0.629432 | 0.133713 | 0.278739 | 0.501818 | 0.21929 | 0.114228 |
| length2 | 137 | 0.275533 | 0.403625 | 0.317354 | 0.293783 | 0.0480532 | 0.0161929 | -0.0105279 |
| length3 | 149 | 0.115569 | 0.271699 | 0.574642 | 0.429148 | -0.0869549 | -0.0770776 | -0.057463 |
| length4 | 183 | 0.0693057 | 0.236423 | 0.706856 | 0.634797 | -0.0690677 | -0.0695552 | -0.0606753 |
| length5 | 188 | 0.0532738 | 0.27063 | 0.803149 | 0.66434 | -0.143141 | -0.143191 | -0.131182 |
| band0 | 300 | 0.653083 | 0.73896 | 0.116213 | 0.393625 | 0.595889 | -0.0242042 | 0.00244936 |
| band1 | 300 | 0.28054 | 0.494628 | 0.432826 | 0.67485 | 0.0422578 | -0.114545 | -0.0816941 |
| band2 | 300 | 0.0184386 | 0.128575 | 0.856592 | 0.201304 | -0.0254337 | 0.0692641 | -0.0245845 |

### LR9

| Forecast | Run MSE | Run RMSE | Run MAE | Pattern MSE | Pattern RMSE | Pattern MAE |
|---|---|---|---|---|---|---|
| Episode | 0.272293 | 0.521817 | 0.336823 | 0.068434 | 0.261599 | 0.168012 |
| Step | 0.858156 | 0.926367 | 0.721413 | 0.654298 | 0.808887 | 0.643997 |
| Additive zero | 0.460512 | 0.67861 | 0.468109 | 0.256653 | 0.50661 | 0.299847 |
| Length | 0.26937 | 0.519009 | 0.351368 | 0.0655117 | 0.255953 | 0.198789 |
| Length and band | 0.258196 | 0.50813 | 0.336743 | 0.0543372 | 0.233103 | 0.160556 |

The length-control gain subtracts the amplitude penalty 0.124959 from twice the within-length alignment 0.122037. The gain of the finer length-and-band control over length is 0.0111745 and the episode gain over that finer control is -0.0140968 squared nats. These are descriptive decompositions.

| Component | Observed excess | Episode | Observed less episode | Step | Observed less step |
|---|---|---|---|---|---|
| 20% mixture | 0.638295 | 0.661135 | -0.0228403 | 1.45712 | -0.818826 |
| 20% same information | 0.084877 | 0 | 0.084877 | 0 | 0.084877 |
| 50% mixture | 0.346789 | 0.398089 | -0.0512995 | 0.763795 | -0.417006 |
| 50% same information | 0.0291705 | 0 | 0.0291705 | 0 | 0.0291705 |
| 20% increment | 0.553418 | 0.661135 | -0.107717 | 1.45712 | -0.903703 |
| 50% increment | 0.317619 | 0.398089 | -0.08047 | 0.763795 | -0.446176 |
| Interaction | 0.235799 | 0.263046 | -0.0272473 | 0.693326 | -0.457527 |

| Component | Named vs neutral raw | Other vs neutral raw | Named vs other raw | Named vs neutral excess | Other vs neutral excess | Named vs other excess |
|---|---|---|---|---|---|---|
| 20% mixture | 1.16395 | 0.0499006 | 1.11405 | 0.689696 | 0.0514009 | 0.638295 |
| 20% same information | 0.606875 | 0.0462459 | 0.560629 | 0.132623 | 0.0477463 | 0.084877 |
| 50% mixture | 0.868319 | 0.0457775 | 0.822541 | 0.394067 | 0.0472778 | 0.346789 |
| 50% same information | 0.551584 | 0.0466611 | 0.504923 | 0.077332 | 0.0481615 | 0.0291705 |
| 20% increment | 0.557072 | 0.00365463 | 0.553418 | 0.557072 | 0.00365463 | 0.553418 |
| 50% increment | 0.316735 | -0.000883642 | 0.317619 | 0.316735 | -0.000883642 | 0.317619 |
| Interaction | 0.240337 | 0.00453827 | 0.235799 | 0.240337 | 0.00453827 | 0.235799 |

Mean absolute movement averages itemwise magnitudes. Gross increases and decreases refer to absolute excess, without any assertion about realized harm. The interaction row differences the two magnitude changes at the item level before splitting by sign.

| Reference | Change | Net magnitude change | Descriptive 95% interval | Gross increase | Gross decrease | Mean absolute movement |
|---|---|---|---|---|---|---|
| named vs neutral | 20% increment | 0.509172 | [0.461131, 0.557213] | 0.551433 | 0.0422608 | 0.650845 |
| named vs neutral | 50% increment | 0.259957 | [0.2257, 0.294213] | 0.307359 | 0.0474023 | 0.412143 |
| named vs neutral | Interaction | 0.249216 | [0.221388, 0.277043] | 0.329491 | 0.0802753 | 0.432552 |
| other vs neutral | 20% increment | -2.24426e-05 | [-0.0226845, 0.0226396] | 0.0674959 | 0.0675183 | 0.162316 |
| other vs neutral | 50% increment | 0.0217172 | [0.00620104, 0.0372334] | 0.0565599 | 0.0348427 | 0.115882 |
| other vs neutral | Interaction | -0.0217397 | [-0.0444604, 0.000981088] | 0.0749181 | 0.0966578 | 0.205331 |
| named vs other | 20% increment | 0.47165 | [0.440034, 0.503265] | 0.539223 | 0.0675737 | 0.683057 |
| named vs other | 50% increment | 0.233551 | [0.200718, 0.266385] | 0.293584 | 0.0600324 | 0.429104 |
| named vs other | Interaction | 0.238099 | [0.196707, 0.27949] | 0.343502 | 0.105404 | 0.468109 |

| Group | IDs | Mean interaction | Absolute movement | Normalized cancellation | Episode gain over step | Over zero | Over length | Over length and band |
|---|---|---|---|---|---|---|---|---|
| all | 900 | 0.235799 | 0.468109 | 0.496274 | 0.585864 | 0.188219 | -0.00292231 | -0.0140968 |
| nonempty | 796 | 0.10099 | 0.363653 | 0.722289 | 0.662409 | 0.00510007 | -0.00330412 | -0.0159386 |
| length0 | 104 | 1.26761 | 1.26761 | 0 | 0 | 1.58979 | 0 | 0 |
| length1 | 148 | 0.237646 | 0.414077 | 0.426084 | 0.672706 | 0.195373 | 0.161576 | 0.0525565 |
| length2 | 162 | 0.0866943 | 0.308092 | 0.718609 | 0.68945 | -0.00476891 | -0.00440546 | -0.00434022 |
| length3 | 152 | 0.0514284 | 0.328716 | 0.843548 | 0.686981 | -0.0268608 | -0.0289453 | -0.0226466 |
| length4 | 151 | 0.0698873 | 0.347266 | 0.79875 | 0.618099 | -0.0439791 | -0.0484747 | -0.0348535 |
| length5 | 183 | 0.0699567 | 0.414598 | 0.831266 | 0.646293 | -0.0730019 | -0.0771054 | -0.0604219 |
| band0 | 300 | 0.0228653 | 0.359725 | 0.936437 | 1.22828 | -0.00788801 | 0.0349649 | -0.00622971 |
| band1 | 300 | 0.666185 | 0.758478 | 0.121683 | 0.364713 | 0.591491 | -0.0471391 | -0.019462 |
| band2 | 300 | 0.0183474 | 0.286126 | 0.935876 | 0.164598 | -0.0189454 | 0.00340729 | -0.0165987 |

### Equal worlds

| Forecast | Run MSE | Run RMSE | Run MAE | Pattern MSE | Pattern RMSE | Pattern MAE |
|---|---|---|---|---|---|---|
| Episode | 0.25255 | 0.502544 | 0.322493 | 0.0849166 | 0.291404 | 0.174165 |
| Step | 0.757112 | 0.870122 | 0.667101 | 0.589478 | 0.767775 | 0.596654 |
| Additive zero | 0.448779 | 0.669909 | 0.461082 | 0.281145 | 0.530231 | 0.322413 |
| Length | 0.239508 | 0.489396 | 0.348302 | 0.0718746 | 0.268094 | 0.205996 |
| Length and band | 0.228197 | 0.477699 | 0.321304 | 0.0605633 | 0.246096 | 0.168066 |

The length-control gain subtracts the amplitude penalty 0.157076 from twice the within-length alignment 0.144034. The gain of the finer length-and-band control over length is 0.0113113 and the episode gain over that finer control is -0.0243533 squared nats. These are descriptive decompositions.

## Interpretation and reconstruction

Normalized cancellation is one minus the magnitude of the signed mean divided by mean absolute movement. It and signed directional consistency are suppressed at or below 0.01 nat of mean absolute movement. Run cancellation can include finite-seed noise. Average within-seed cancellation excludes the separate between-seed term. Partition vectors give within-group, between-group and total cancellation in that order. Length and band partitions overlap.

Simulator forecasts are stored signed excesses, rounded to ten decimal places. The generator clipped probabilities at one billionth from the endpoints. Whether clipping bound these predictions is unknown. No new clipping or scaling was applied. Exact neutral forecasts are unavailable. Shared low-precision inference and reply boundaries can affect scores. The straddle counts and candidate-pair mass distributions are diagnostics only. These uncertain probes do not establish actual outcomes, event calibration or planner regret.

The JSON metrics include all groups and checks. The compressed probe metadata gives the ordered IDs, lengths, bands, exact probabilities in named, other, neutral order and six simulator fields. The compressed blocks contain raw task-minus-neutral differences in that ID order for M10, S, M10m and S5, with named then other within arm. They omit individual reply scores. To recover excess, subtract the matching exact logit difference. The compressed seed distributions use seed order 3 through 14. Input hashes and software versions are in `inputs.json`.
