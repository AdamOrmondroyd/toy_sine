import numpy as np
from toy_sine import toy_sine

read_resume = False
# Ns = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
# repeats = 10
Ns = np.array([9])
# repeats = 1
adaptive = True
repeat_nums = [0]

for x_errors in [False, True]:
    # for line_or_sine in ["line"]:  # ("flat", "line", "sine"):
    for line_or_sine in ["flat", "line", "sine"]:
        # for line_or_sine in ("flat", "line"):
        print(line_or_sine)
        if x_errors:
            print("x errors")
        for use_multinest in [False, True]:
            if not use_multinest:
                use_xmeanss = [False, True]
            else:
                use_xmeanss = [False]
            for use_xmeans in use_xmeanss:
                print(use_xmeans)
                for repeat_num in repeat_nums:
                    for N in Ns:
                        toy_sine(
                            line_or_sine,
                            N,
                            x_errors,
                            read_resume,
                            adaptive,
                            repeat_num,
                            use_multinest,
                            use_xmeans,
                        )
