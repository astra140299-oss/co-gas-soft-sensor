
# CO Gas Soft Sensor

A machine learning-based soft sensor for estimating carbon monoxide (CO) concentration in a simulated marine engine room.

## Project Overview

This project uses an Artificial Neural Network (ANN) to estimate CO concentration based on four input variables:

- Gas sensor ratio (Rs/R0)
- Room temperature
- Relative humidity
- Ventilation fan speed

## Method

- Python and Scikit-learn
- MLPRegressor
- Tanh activation function
- L-BFGS solver
- 70% training and 30% testing data

## Results

| Parameter | Result |
|---|---:|
| Selected architecture | JST (3,) |
| Training RMSE | 0.711 ppm |
| Testing RMSE | 0.832 ppm |
| Alarm threshold | 22 ppm |
| False Negative | 0 |
| False Positive | 5 |

## Features

- Neural network model comparison
- Alarm threshold evaluation
- Feature ablation analysis
- Extrapolation testing

## Disclaimer

This project uses simulated data for educational purposes and is not a validated industrial safety system.
