## Test → Test (self-check): accuracy and balanced accuracy, %

| Split | Method | Training | Classified | Majority rate, % | Accuracy, % | Balanced accuracy, % | Refusals | Note |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| German · Zhuravlyov split · training 336 (196, 140) | SVM | 664 | 664 | 75.90 | 90.51 | 82.66 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | Random Forest | 664 | 664 | 75.90 | 100.00 | 100.00 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Euclidean, k = 3 | 664 | 664 | 75.90 | 71.08 | 54.50 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Euclidean, k = 5 | 664 | 664 | 75.90 | 73.04 | 53.66 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Chebyshev, k = 3 | 664 | 664 | 75.90 | 70.48 | 53.68 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Chebyshev, k = 5 | 664 | 664 | 75.90 | 73.80 | 55.65 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Canberra, k = 3 | 664 | 664 | 75.90 | 72.29 | 55.51 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Canberra, k = 5 | 664 | 664 | 75.90 | 73.80 | 55.22 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Zhuravlyov, k = 3 | 664 | 664 | 75.90 | 81.93 | 71.25 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | k-NN Zhuravlyov, k = 5 | 664 | 664 | 75.90 | 81.17 | 69.04 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Euclidean, α = 0.1 | 664 | 664 | 75.90 | 75.90 | 50.43 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Euclidean, α = 0.2 | 664 | 664 | 75.90 | 75.90 | 50.43 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Chebyshev, α = 0.1 | 664 | 664 | 75.90 | 76.05 | 50.95 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Chebyshev, α = 0.2 | 664 | 664 | 75.90 | 76.05 | 50.95 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Canberra, α = 0.1 | 664 | 664 | 75.90 | 75.90 | 50.64 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Canberra, α = 0.2 | 664 | 664 | 75.90 | 75.90 | 50.64 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Zhuravlyov, α = 0.1 | 664 | 664 | 75.90 | 77.56 | 55.57 | 6 |  |
| German · Zhuravlyov split · training 336 (196, 140) | CS-model Zhuravlyov, α = 0.2 | 664 | 664 | 75.90 | 78.01 | 56.29 | 3 |  |
| German · Euclidean split · training 341 (173, 168) | SVM | 659 | 659 | 79.97 | 81.03 | 52.94 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | Random Forest | 659 | 659 | 79.97 | 100.00 | 100.00 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | k-NN Euclidean, k = 3 | 659 | 659 | 79.97 | 77.69 | 56.53 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | k-NN Euclidean, k = 5 | 659 | 659 | 79.97 | 77.24 | 52.83 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | k-NN Chebyshev, k = 3 | 659 | 659 | 79.97 | 77.54 | 56.15 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | k-NN Chebyshev, k = 5 | 659 | 659 | 79.97 | 77.39 | 53.50 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | k-NN Canberra, k = 3 | 659 | 659 | 79.97 | 77.54 | 56.72 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | k-NN Canberra, k = 5 | 659 | 659 | 79.97 | 78.00 | 54.16 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | CS-model Euclidean, α = 0.1 | 659 | 659 | 79.97 | 0.00 | 0.00 | 659 |  |
| German · Euclidean split · training 341 (173, 168) | CS-model Euclidean, α = 0.2 | 659 | 659 | 79.97 | 0.00 | 0.00 | 659 |  |
| German · Euclidean split · training 341 (173, 168) | CS-model Chebyshev, α = 0.1 | 659 | 659 | 79.97 | 0.00 | 0.00 | 659 |  |
| German · Euclidean split · training 341 (173, 168) | CS-model Chebyshev, α = 0.2 | 659 | 659 | 79.97 | 0.00 | 0.00 | 659 |  |
| German · Euclidean split · training 341 (173, 168) | CS-model Canberra, α = 0.1 | 659 | 659 | 79.97 | 80.12 | 50.38 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | CS-model Canberra, α = 0.2 | 659 | 659 | 79.97 | 80.12 | 50.38 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | SVM | 633 | 633 | 80.57 | 81.83 | 53.56 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | Random Forest | 633 | 633 | 80.57 | 100.00 | 100.00 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | k-NN Euclidean, k = 3 | 633 | 633 | 80.57 | 77.09 | 54.32 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | k-NN Euclidean, k = 5 | 633 | 633 | 80.57 | 78.20 | 52.85 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | k-NN Chebyshev, k = 3 | 633 | 633 | 80.57 | 76.30 | 54.45 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | k-NN Chebyshev, k = 5 | 633 | 633 | 80.57 | 76.78 | 51.66 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | k-NN Canberra, k = 3 | 633 | 633 | 80.57 | 76.78 | 55.36 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | k-NN Canberra, k = 5 | 633 | 633 | 80.57 | 79.15 | 55.60 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | CS-model Euclidean, α = 0.1 | 633 | 633 | 80.57 | 0.00 | 0.00 | 633 |  |
| German · Chebyshev split · training 367 (190, 177) | CS-model Euclidean, α = 0.2 | 633 | 633 | 80.57 | 0.00 | 0.00 | 633 |  |
| German · Chebyshev split · training 367 (190, 177) | CS-model Chebyshev, α = 0.1 | 633 | 633 | 80.57 | 0.00 | 0.00 | 633 |  |
| German · Chebyshev split · training 367 (190, 177) | CS-model Chebyshev, α = 0.2 | 633 | 633 | 80.57 | 0.00 | 0.00 | 633 |  |
| German · Chebyshev split · training 367 (190, 177) | CS-model Canberra, α = 0.1 | 633 | 633 | 80.57 | 80.73 | 50.41 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | CS-model Canberra, α = 0.2 | 633 | 633 | 80.57 | 80.73 | 50.41 | 0 |  |

*The test sample on itself, the same way: how well the test objects explain each other. Resubstitution as in Definition 2, on the test sample. Training and Classified: the numbers of objects (the mean over the rounds). Majority rate: the share of the larger class among the classified objects. Balanced accuracy: the mean recall of the two classes. Refusals count as errors (Definition 3).*
