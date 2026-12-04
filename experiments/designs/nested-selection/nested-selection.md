## Selection inside folds: accuracy and balanced accuracy, %

| Split | Case | Method | Rounds | Training | Classified | Majority rate, % | Accuracy, % | SD | Min | Max | Balanced accuracy, % | Balanced SD | Balanced min | Balanced max | Refusals | Note |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | SVM | 10 | 462.10 | 100 | 70 | 73.40 | 2.95 | 68.00 | 77.00 | 62.43 | 4.82 | 54.29 | 71.19 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | Random Forest | 10 | 462.10 | 100 | 70 | 73.30 | 3.20 | 68.00 | 78.00 | 63.50 | 4.21 | 58.33 | 72.86 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Euclidean, k = 3 | 10 | 462.10 | 100 | 70 | 63.90 | 4.68 | 56.00 | 71.00 | 52.12 | 4.88 | 42.86 | 60.24 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Euclidean, k = 5 | 10 | 462.10 | 100 | 70 | 65.90 | 3.11 | 61.00 | 73.00 | 52.88 | 4.22 | 45.48 | 61.67 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Chebyshev, k = 3 | 10 | 462.10 | 100 | 70 | 62.50 | 3.37 | 56.00 | 68.00 | 52.83 | 4.17 | 45.71 | 57.86 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Chebyshev, k = 5 | 10 | 462.10 | 100 | 70 | 64.00 | 4.22 | 57.00 | 71.00 | 52.48 | 4.87 | 42.62 | 61.19 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Canberra, k = 3 | 10 | 462.10 | 100 | 70 | 66.20 | 3.39 | 61.00 | 70.00 | 54.81 | 5.09 | 47.38 | 61.43 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Canberra, k = 5 | 10 | 462.10 | 100 | 70 | 66.40 | 3.50 | 59.00 | 70.00 | 52.86 | 4.17 | 45.95 | 59.52 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Zhuravlyov, k = 3 | 10 | 462.10 | 100 | 70 | 72.30 | 5.03 | 65.00 | 80.00 | 61.64 | 5.44 | 54.52 | 72.38 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | k-NN Zhuravlyov, k = 5 | 10 | 462.10 | 100 | 70 | 73.40 | 3.24 | 68.00 | 79.00 | 61.95 | 3.48 | 57.62 | 68.81 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Euclidean, α = 0.1 | 10 | 462.10 | 100 | 70 | 24.00 | 12.65 | 0.00 | 30.00 | 40.00 | 21.08 | 0.00 | 50.00 | 20 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Euclidean, α = 0.2 | 10 | 462.10 | 100 | 70 | 24.00 | 12.65 | 0.00 | 30.00 | 40.00 | 21.08 | 0.00 | 50.00 | 20 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Chebyshev, α = 0.1 | 10 | 462.10 | 100 | 70 | 45.80 | 20.62 | 29.00 | 70.00 | 49.67 | 0.63 | 48.33 | 50.24 | 0.40 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Chebyshev, α = 0.2 | 10 | 462.10 | 100 | 70 | 45.80 | 20.62 | 29.00 | 70.00 | 49.67 | 0.63 | 48.33 | 50.24 | 0.40 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Canberra, α = 0.1 | 10 | 462.10 | 100 | 70 | 8.70 | 14.02 | 0.00 | 30.00 | 14.31 | 23.08 | 0.00 | 50.00 | 70.40 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Canberra, α = 0.2 | 10 | 462.10 | 100 | 70 | 8.70 | 14.02 | 0.00 | 30.00 | 14.31 | 23.08 | 0.00 | 50.00 | 70.40 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Zhuravlyov, α = 0.1 | 10 | 462.10 | 100 | 70 | 70.30 | 1.70 | 68.00 | 73.00 | 51.17 | 2.19 | 48.57 | 55.00 | 0 |  |
| German · Zhuravlyov split · training 336 (196, 140) | 10 folds | CS-model Zhuravlyov, α = 0.2 | 10 | 462.10 | 100 | 70 | 70.30 | 1.70 | 68.00 | 73.00 | 51.17 | 2.19 | 48.57 | 55.00 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | SVM | 10 | 452.20 | 100 | 70 | 70.00 | 1.89 | 66.00 | 72.00 | 51.62 | 2.79 | 47.14 | 57.14 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | Random Forest | 10 | 452.20 | 100 | 70 | 66.10 | 3.54 | 62.00 | 72.00 | 57.21 | 5.01 | 48.10 | 65.71 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | k-NN Euclidean, k = 3 | 10 | 452.20 | 100 | 70 | 62.40 | 3.78 | 57.00 | 68.00 | 54.95 | 6.47 | 46.43 | 63.81 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | k-NN Euclidean, k = 5 | 10 | 452.20 | 100 | 70 | 61.70 | 3.06 | 58.00 | 68.00 | 52.55 | 4.18 | 47.38 | 60.95 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | k-NN Chebyshev, k = 3 | 10 | 452.20 | 100 | 70 | 59.90 | 3.14 | 54.00 | 64.00 | 53.74 | 3.99 | 47.14 | 59.05 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | k-NN Chebyshev, k = 5 | 10 | 452.20 | 100 | 70 | 60.30 | 3.47 | 55.00 | 65.00 | 52.98 | 3.73 | 46.67 | 58.10 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | k-NN Canberra, k = 3 | 10 | 452.20 | 100 | 70 | 63.30 | 3.30 | 56.00 | 68.00 | 55.12 | 3.79 | 48.57 | 60.00 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | k-NN Canberra, k = 5 | 10 | 452.20 | 100 | 70 | 62.80 | 3.39 | 57.00 | 68.00 | 52.86 | 4.56 | 46.43 | 59.05 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | CS-model Euclidean, α = 0.1 | 10 | 452.20 | 100 | 70 | 57.40 | 19.87 | 27.00 | 71.00 | 49.67 | 2.75 | 45.00 | 53.57 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | CS-model Euclidean, α = 0.2 | 10 | 452.20 | 100 | 70 | 57.30 | 19.80 | 27.00 | 71.00 | 49.60 | 2.65 | 45.00 | 52.86 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | CS-model Chebyshev, α = 0.1 | 10 | 452.20 | 100 | 70 | 55.50 | 16.15 | 32.00 | 73.00 | 50.31 | 3.47 | 45.95 | 56.90 | 0.20 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | CS-model Chebyshev, α = 0.2 | 10 | 452.20 | 100 | 70 | 56.10 | 16.20 | 32.00 | 73.00 | 50.55 | 3.53 | 45.95 | 56.90 | 0 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | CS-model Canberra, α = 0.1 | 10 | 452.20 | 100 | 70 | 61.30 | 16.59 | 30.00 | 71.00 | 51.40 | 2.19 | 48.10 | 54.05 | 0.40 |  |
| German · Euclidean split · training 341 (173, 168) | 10 folds | CS-model Canberra, α = 0.2 | 10 | 452.20 | 100 | 70 | 61.20 | 16.57 | 30.00 | 71.00 | 51.33 | 2.21 | 48.10 | 54.05 | 0.30 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | SVM | 10 | 467.90 | 100 | 70 | 69.60 | 2.80 | 66.00 | 74.00 | 51.33 | 3.17 | 48.57 | 57.62 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | Random Forest | 10 | 467.90 | 100 | 70 | 67.10 | 3.57 | 64.00 | 74.00 | 57.17 | 4.80 | 51.43 | 65.00 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | k-NN Euclidean, k = 3 | 10 | 467.90 | 100 | 70 | 61.50 | 3.84 | 52.00 | 65.00 | 52.88 | 4.71 | 41.90 | 57.86 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | k-NN Euclidean, k = 5 | 10 | 467.90 | 100 | 70 | 61.30 | 3.53 | 54.00 | 68.00 | 52.64 | 3.17 | 49.29 | 60.00 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | k-NN Chebyshev, k = 3 | 10 | 467.90 | 100 | 70 | 59.40 | 5.76 | 52.00 | 68.00 | 52.43 | 6.12 | 45.48 | 62.86 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | k-NN Chebyshev, k = 5 | 10 | 467.90 | 100 | 70 | 61.30 | 3.43 | 55.00 | 67.00 | 54.45 | 4.14 | 46.90 | 60.71 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | k-NN Canberra, k = 3 | 10 | 467.90 | 100 | 70 | 61.00 | 4.08 | 56.00 | 67.00 | 53.86 | 4.76 | 46.67 | 61.19 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | k-NN Canberra, k = 5 | 10 | 467.90 | 100 | 70 | 61.70 | 3.43 | 56.00 | 67.00 | 53.12 | 3.95 | 47.62 | 58.81 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | CS-model Euclidean, α = 0.1 | 10 | 467.90 | 100 | 70 | 66.00 | 11.09 | 35.00 | 73.00 | 50.76 | 3.42 | 45.00 | 55.95 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | CS-model Euclidean, α = 0.2 | 10 | 467.90 | 100 | 70 | 66.00 | 11.09 | 35.00 | 73.00 | 50.76 | 3.42 | 45.00 | 55.95 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | CS-model Chebyshev, α = 0.1 | 10 | 467.90 | 100 | 70 | 46.10 | 16.57 | 30.00 | 68.00 | 48.26 | 3.01 | 43.10 | 52.62 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | CS-model Chebyshev, α = 0.2 | 10 | 467.90 | 100 | 70 | 47.80 | 18.12 | 30.00 | 68.00 | 49.00 | 2.43 | 43.10 | 51.67 | 0 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | CS-model Canberra, α = 0.1 | 10 | 467.90 | 100 | 70 | 67.70 | 3.23 | 62.00 | 72.00 | 52.55 | 2.79 | 49.29 | 56.67 | 0.50 |  |
| German · Chebyshev split · training 367 (190, 177) | 10 folds | CS-model Canberra, α = 0.2 | 10 | 467.90 | 100 | 70 | 68.60 | 4.20 | 62.00 | 76.00 | 53.19 | 3.90 | 49.29 | 61.90 | 0.10 |  |

*R-IPS picks the training sample from each fold's training objects only: an honest estimate of selection and fit together. Stratified 10-fold, seed 42; in each fold R-IPS (the article's defaults, the split's metric) on the fold's training objects; fitted on its training sample, the held-out fold classified. Training and Classified: the numbers of objects (the mean over the rounds). Majority rate: the share of the larger class among the classified objects. Balanced accuracy: the mean recall of the two classes. Refusals count as errors (Definition 3). Repeated: the mean over the rounds, the standard deviation (n − 1), the minimum and the maximum.*
