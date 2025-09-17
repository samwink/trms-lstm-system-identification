load('TRMSdata.mat');

% Create a time vector for plotting
t = 1:length(U);

% Plotting Inputs and Outputs on separate subplots for clarity
figure('Name', 'TRMS Data Analysis', 'Position', [100 100 1000 700]);

% Plot Main Rotor Input and Pitch Output
subplot(3,1,1);
yyaxis left;
plot(t, U(:,1), 'b-', 'LineWidth', 1.5);
ylabel('Main Rotor (U1)');
ylim([0.6 1.1]);

yyaxis right;
plot(t, Y(:,1), 'r-', 'LineWidth', 1.5);
ylabel('Pitch (Y1)');
title('Direct Effect: Main Rotor Input vs. Pitch Output');
legend('U1 (Input)', 'Y1 (Output)');
grid on;

% Plot Main Rotor Input and Yaw Output 
subplot(3,1,2);
yyaxis left;
plot(t, U(:,1), 'b-', 'LineWidth', 1.5);
ylabel('Main Rotor (U1)');
ylim([0.6 1.1]);

yyaxis right;
plot(t, Y(:,2), 'm-', 'LineWidth', 1.5);
ylabel('Yaw (Y2)');
title('Cross-Coupling: Main Rotor Input vs. Yaw Output');
legend('U1 (Input)', 'Y2 (Output)');
grid on;

% Plot Tail Rotor Input 
subplot(3,1,3);
plot(t, U(:,2), 'k-', 'LineWidth', 1.5);
ylabel('Tail Rotor (U2)');
xlabel('Time Sample');
title('Constant Tail Rotor Input');
ylim([1.4 1.6]); 
grid on;