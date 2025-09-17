% 1. Load the data file from its folder
load('TRMSdata.mat');

% 2. Visually confirm dataset
figure;
subplot(2,1,1);
plot(U);
title('Raw Inputs (U)');
legend('U1 (Main Rotor)', 'U2 (Tail Rotor)');

subplot(2,1,2);
plot(Y);
title('Raw Outputs (Y)');
legend('Y1 (Pitch)', 'Y2 (Yaw Rate)');
xlabel('Time Sample');

% 3.Split ratio defined 
train_ratio = 0.75;
num_samples = size(U, 1);
num_train = floor(train_ratio * num_samples);

% 4. Split the INPUTS
U_train = U(1:num_train, :);
U_test = U(num_train+1:end, :);

% 5. Split the OUTPUTS
Y_train = Y(1:num_train, :);
Y_test = Y(num_train+1:end, :);

% 6. Calculating mean and standard deviation for INPUTS on the TRAINING SET only
U_mean = mean(U_train);
U_std = std(U_train);

% 6a. IDENTIFY AND HANDLE CONSTANT CHANNELS:
% Find any standard deviation that is zero (or very close to it)
constantU = U_std < eps; 
if any(constantU)
    fprintf('Warning: Constant input channel detected. Replacing zero std with 1 to avoid division by zero.\n');
    U_std(constantU) = 1; % Replace zero standard deviation with 1
end

% 7. Calculating mean and standard deviation for OUTPUTS on the TRAINING SET only
Y_mean = mean(Y_train);
Y_std = std(Y_train);

% 7a. IDENTIFY AND HANDLE CONSTANT CHANNELS:
constantY = Y_std < eps;
if any(constantY)
    fprintf('Warning: Constant output channel detected. Replacing zero std with 1 to avoid division by zero.\n');
    Y_std(constantY) = 1;
end

% 8. Normalize the TRAINING data
U_train_norm = (U_train - U_mean) ./ U_std;
Y_train_norm = (Y_train - Y_mean) ./ Y_std;

% 9. Normalize the TEST data using the TRAINING statistics
U_test_norm = (U_test - U_mean) ./ U_std;
Y_test_norm = (Y_test - Y_mean) ./ Y_std;


% 10. Define the lookback window
numTimesteps = 20; % The LSTM will look at the past 20 samples

% 11. Create empty CELL arrays to hold the sequences
XTrainCell = {};
YTrainCell = {};

% 12. Looping through the training data to create sequences
for i = numTimesteps:size(U_train_norm, 1)
    % The input (X) is a sequence of past inputs AND outputs
    past_data = [U_train_norm(i-numTimesteps+1:i, :) Y_train_norm(i-numTimesteps+1:i, :)];
    XTrainCell{end+1, 1} = past_data; % Dimensions: [20, 4]

    % The target (Y) is the output at the current timestep.
    % We need to replicate it to create a sequence of the same length (20) as the input.
    target_value = Y_train_norm(i, :)';
    YTrainCell{end+1, 1} = repmat(target_value, 1, numTimesteps); % Dimensions: [2, 20]
end

% 12a. Transpose each PREDICTOR sequence to be [numFeatures, numTimesteps]
XTrainCell = cellfun(@(x) x', XTrainCell, 'UniformOutput', false);

% 12b. Let's check the dimensions
fprintf('Dimensions of first XTrain sequence: '); disp(size(XTrainCell{1})); % Should be [4, 20]
fprintf('Dimensions of first YTrain sequence: '); disp(size(YTrainCell{1})); % Should be [2, 20]

% 13. Define the layers of the LSTM network
numFeatures = 4; % Number of input features per timestep: [U1, U2, Y1, Y2]
numResponses = 2; % Number of outputs to predict: [Y1, Y2]

layers = [ ...
    sequenceInputLayer(numFeatures)
    lstmLayer(50, 'OutputMode', 'sequence')
    batchNormalizationLayer()               % NEW LAYER: Stabilizes learning
    fullyConnectedLayer(25)
    dropoutLayer(0.1)
    fullyConnectedLayer(numResponses)
    regressionLayer];

% 14. Create a dedicated validation set from the training data
numVal = 50;
XValCell = XTrainCell(end-numVal+1:end);
YValCell = YTrainCell(end-numVal+1:end); % This now also has sequences of size [2, 20]

% And use the rest for actual training
XTrainCell_Train = XTrainCell(1:end-numVal);
YTrainCell_Train = YTrainCell(1:end-numVal);

% 15. Specify the training options
options = trainingOptions('adam', ...
    'MaxEpochs', 100, ...
    'GradientThreshold', 1, ...
    'GradientThresholdMethod', 'l2norm', ... % NEW LINE: Use L2 norm method
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropPeriod', 50, ...
    'LearnRateDropFactor', 0.5, ...
    'Verbose', 1, ...
    'Plots', 'training-progress', ...
    'ValidationData', {XValCell, YValCell}, ... % Use the correctly formatted validation cell arrays
    'Shuffle', 'every-epoch');

% 16. Train the network!
net = trainNetwork(XTrainCell_Train, YTrainCell_Train, layers, options);


%% 17. -------------------------- TEST THE MODEL --------------------------

% 17a. Format the TEST data into a cell array (EXACTLY like training data)
XTestCell = {};
YTest_Targets = []; 

for i = numTimesteps:size(U_test_norm, 1)
    % Create the input sequence [U1, U2, Y1, Y2] for the past 'numTimesteps'
    past_data = [U_test_norm(i-numTimesteps+1:i, :) Y_test_norm(i-numTimesteps+1:i, :)];
    
    % Transpose the sequence to be [numFeatures, numTimesteps] and store in cell
    XTestCell{end+1, 1} = past_data'; % Dimensions: [4, 20]

    % Store the true output value for this timestep (we'll use this later)
    YTest_Targets = [YTest_Targets; Y_test_norm(i, :)];
end

% 17b. Let's check the dimensions of the first TEST sequence
fprintf('Dimensions of first XTest sequence: '); disp(size(XTestCell{1}));
% Should be: [4, 20]

% 17c. Use the trained network to predict the outputs for the test data
fprintf('Making predictions on the test set...\n');
YPred_norm_cell = predict(net, XTestCell);
% The output is a cell array of sequences, each [2, 20]

% 17d. Extract only the LAST timestep from each predicted sequence
% We only care about the final prediction, not the 19 intermediate ones
YPred_norm_last = cellfun(@(x) x(:, end), YPred_norm_cell, 'UniformOutput', false);
% Convert the cell array to a matrix: [numTestSamples, 2]
YPred_norm = cat(2, YPred_norm_last{:})';

% 18. -------------------------- ANALYZE RESULTS --------------------------

% 18a. Reverse the normalization to get predictions back in original units
YPred = (YPred_norm .* Y_std) + Y_mean;

% 18b. Also un-normalize the true target values for the test set
YTest_Targets_Original = (YTest_Targets .* Y_std) + Y_mean;

% 18c. Calculate the Root Mean Squared Error (RMSE) - a standard error measure
rmse = sqrt(mean((YPred - YTest_Targets_Original).^2));
fprintf('Final Test RMSE:\n');
fprintf('  For Y1 (Pitch):     %.4f\n', rmse(1));
fprintf('  For Y2 (Yaw Rate):  %.4f\n', rmse(2));

% 18d. Calculate the Fit Percentage for each output channel
fit_percentage = zeros(1, numResponses); % Pre-allocate a vector to store fit values

for i = 1:numResponses
    numerator = norm(YPred(:, i) - YTest_Targets_Original(:, i));
    denominator = norm(YTest_Targets_Original(:, i) - mean(YTest_Targets_Original(:, i)));
    fit_percentage(i) = (1 - (numerator / denominator)) * 100; % Store result in the vector
    fprintf('Fit Percentage for Y%d: %.2f%%\n', i, fit_percentage(i));
end

%% 19. -------------------------- PLOT THE RESULTS --------------------------
% This creates a visual proof of your model's performance

% Create a time vector for the test set
testTime = (1:size(YPred, 1))';

figure('Name', 'LSTM Model Performance on Test Set', 'Position', [100 100 1200 600]);

% Plot for Pitch (Y1)
subplot(2,1,1);
plot(testTime, YTest_Targets_Original(:,1), 'k-', 'LineWidth', 1.5, 'DisplayName', 'True Pitch');
hold on;
plot(testTime, YPred(:,1), 'r--', 'LineWidth', 1.5, 'DisplayName', 'Predicted Pitch');
title(sprintf('Pitch Angle (Y1) - Test Set | RMSE: %.4f, Fit: %.2f%%', rmse(1), fit_percentage(1)));
ylabel('Pitch Value');
legend('Location', 'best');
grid on;

% Plot for Yaw Rate (Y2)
subplot(2,1,2);
plot(testTime, YTest_Targets_Original(:,2), 'k-', 'LineWidth', 1.5, 'DisplayName', 'True Yaw Rate');
hold on;
plot(testTime, YPred(:,2), 'b--', 'LineWidth', 1.5, 'DisplayName', 'Predicted Yaw Rate');
title(sprintf('Yaw Rate (Y2) - Test Set | RMSE: %.4f, Fit: %.2f%%', rmse(2), fit_percentage(2)));
ylabel('Yaw Rate Value');
xlabel('Test Sample Index');
legend('Location', 'best');
grid on;

fprintf('\nModel evaluation complete. Check the plots for visual performance analysis.\n');