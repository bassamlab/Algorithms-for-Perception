close all; clear; clc;

%% Parameters
dt = 0.1;
num_steps = 100;

%% True trajectory
px_true = linspace(0,20,num_steps);
py_true = 2*sin(px_true/4);

theta_true = atan2(diff([py_true(1) py_true]), diff([px_true(1) px_true]));

%% Measurement noise
pos_noise = 0.3;
theta_noise = deg2rad(5);

%% State definition
x = [0 0 0 0 0 0]';
P = eye(6);

H = [
1 0 0 0 0 0
0 1 0 0 0 0
0 0 0 0 1 0
];

R = diag([pos_noise^2 pos_noise^2 theta_noise^2]);

%% Transition matrix (same as C++)
F = [
1 0 dt 0 0 0
0 1 0 dt 0 0
0 0 1 0 0 0
0 0 0 1 0 0
0 0 0 0 1 dt
0 0 0 0 0 1
];

%% Wiener process model (same as C++)

q_ax = 0.5;
q_ay = 0.5;
q_yaw = 0.2;

W = diag([q_ax q_ay q_yaw]);

dt2 = 0.5*dt^2;

G = [
dt2 0 0
0 dt2 0
dt 0 0
0 dt 0
0 0 dt2
0 0 dt
];

Q = G * W * G';

%% Storage
x_est = zeros(6,num_steps);
z_store = zeros(3,num_steps);

sigma_x = zeros(1,num_steps);
sigma_y = zeros(1,num_steps);

%% Simulation loop
for k=1:num_steps

    % Noisy measurements
    z = [
        px_true(k) + randn*pos_noise
        py_true(k) + randn*pos_noise
        theta_true(k) + randn*theta_noise
        ];

    z_store(:,k) = z;

    %% Prediction
    x_pred = F*x;
    P_pred = F*P*F' + Q;

    %% Update
    y = z - H*x_pred;
    S = H*P_pred*H' + R;
    K = P_pred*H'/S;

    x = x_pred + K*y;
    P = (eye(6)-K*H)*P_pred;

    x_est(:,k) = x;

    sigma_x(k) = sqrt(P(1,1));
    sigma_y(k) = sqrt(P(2,2));

end

%% Plot trajectory
subplot(2,1,1)

plot(px_true,py_true,'k--','LineWidth',1.5)
hold on
plot(z_store(1,:),z_store(2,:),'o')
plot(x_est(1,:),x_est(2,:),'LineWidth',2)

legend('True trajectory','Measurements','Estimated trajectory')
xlabel('x [m]')
ylabel('y [m]')
title('Kalman State Estimation')
grid on

%% Orientation over time
subplot(2,1,2)

plot(rad2deg(theta_true),'k--','LineWidth',1.5)
hold on
plot(rad2deg(z_store(3,:)),'o')
plot(rad2deg(x_est(5,:)),'LineWidth',2)

legend('True','Measured','Estimated')
xlabel('Time step')
ylabel('Orientation [deg]')
title('Orientation Estimation')
grid on