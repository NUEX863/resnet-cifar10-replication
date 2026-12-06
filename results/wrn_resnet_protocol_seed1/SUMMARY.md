# WRN experiment results

Matched inputs and optimization: 64k updates, seed 1; block and initialization designs differ.

Primary score: exactly 64,000 updates. The final (164th) epoch is partial. Incomplete runs appear only in progress.csv and learning curves.

- ResNet-20: epoch 164, 64,000 updates, complete; test error 8.20%; 269,722 parameters.
- ResNet-56: epoch 164, 64,000 updates, complete; test error 6.88%; 853,018 parameters.
- WRN-16-2: epoch 164, 64,000 updates, complete; test error 7.28%; 691,674 parameters.
  Training plus evaluation: 0.94 hours; mean 20.5 seconds per recorded interval (last interval may be partial; excludes data loading and checkpoint writes).
- WRN-16-4: epoch 164, 64,000 updates, complete; test error 5.74%; 2,748,890 parameters.
  Training plus evaluation: 1.83 hours; mean 40.2 seconds per recorded interval (last interval may be partial; excludes data loading and checkpoint writes).
- WRN-16-6: epoch 164, 64,000 updates, complete; test error 5.73%; 6,172,122 parameters.
  Training plus evaluation: 4.22 hours; mean 92.7 seconds per recorded interval (last interval may be partial; excludes data loading and checkpoint writes).
