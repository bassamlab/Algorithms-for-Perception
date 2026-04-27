clc; close all; clear;

%% Parameters

num_steps = 120;        % simulation length
history_size = 20;      % 2s history at 10Hz
dt = 0.1;

decay_factor = 0.08;

% thresholds
vel_threshold = 2.0;
yaw_threshold = 1.0;
aspect_ratio_threshold = 1.0;
volume_threshold = 1.0;

% weights
w_association = 0.3;
w_velocity = 0.1;
w_yaw = 0.1;
w_age = 0.3;
w_aspect_ratio = 0.1;
w_volume = 0.1;

%% Synthetic object behavior

association = zeros(1,num_steps);

% entering
association(1:30) = 1;

% stable tracking
association(31:80) = 1;

% leaving FOV
association(81:end) = 0;

% synthetic measurements
velocity = 5 + 0.05*randn(1,num_steps);
yaw_rate = 0.1 + 0.02*randn(1,num_steps);

lengths = 4.5 + 0.05*randn(1,num_steps);
widths  = 1.8 + 0.05*randn(1,num_steps);
heights = 1.6 + 0.02*randn(1,num_steps);

%% Storage

existence = zeros(1,num_steps);

f_age = zeros(1,num_steps);
f_assoc = zeros(1,num_steps);
f_vel = zeros(1,num_steps);
f_yaw = zeros(1,num_steps);
f_ar = zeros(1,num_steps);
f_vol = zeros(1,num_steps);

%% History buffers

hist_assoc = [];
hist_vel = [];
hist_yaw = [];
hist_ar = [];
hist_vol = [];

consecutive_misses = 0;

%% Main loop

for k=1:num_steps

    %% update history
    
    hist_assoc = [hist_assoc association(k)];
    hist_vel = [hist_vel velocity(k)];
    hist_yaw = [hist_yaw yaw_rate(k)];
    
    ar = widths(k)/lengths(k);
    vol = lengths(k)*widths(k)*heights(k);
    
    hist_ar = [hist_ar ar];
    hist_vol = [hist_vol vol];

    % limit history
    if length(hist_assoc) > history_size
        
        hist_assoc(1) = [];
        hist_vel(1) = [];
        hist_yaw(1) = [];
        hist_ar(1) = [];
        hist_vol(1) = [];
        
    end

    N = length(hist_assoc);

    %% age factor
    
    age = k*dt;
    age_k = 0.4;
    age_offset = 5;
    
    f_age(k) = 1/(1 + exp(-age_k*(age-age_offset)));

    %% association factor
    
    f_assoc(k) = sum(hist_assoc)/N;

    %% velocity stability
    
    vel_std = std(hist_vel);
    f_vel(k) = 1 - min(1, vel_std/vel_threshold);

    %% yaw rate stability
    
    yaw_std = std(hist_yaw);
    f_yaw(k) = 1 - min(1, yaw_std/yaw_threshold);

    %% aspect ratio stability
    
    ar_std = std(hist_ar);
    f_ar(k) = 1 - min(1, ar_std/aspect_ratio_threshold);

    %% volume stability
    
    vol_std = std(hist_vol);
    f_vol(k) = 1 - min(1, vol_std/volume_threshold);

    %% weighted probability

    p = ...
        w_association * f_assoc(k) + ...
        w_velocity * f_vel(k) + ...
        w_yaw * f_yaw(k) + ...
        w_age * f_age(k) + ...
        w_aspect_ratio * f_ar(k) + ...
        w_volume * f_vol(k);

    %% consecutive miss tracking

    if association(k) == 0
        consecutive_misses = consecutive_misses + 1;
    else
        consecutive_misses = 0;
    end

    miss_decay = 1 - min(1, consecutive_misses * decay_factor);

    %% history ramp-up
    
    ramp = min(1, N * decay_factor);

    %% final probability
    
    p = p * miss_decay * ramp;
    
    p = max(0,min(1,p));

    existence(k) = p;

end

%% Plot factor evolution

subplot(2,1,1)

plot(f_age,'LineWidth',2)
hold on
plot(f_assoc,'LineWidth',2)
plot(f_vel,'LineWidth',2)
plot(f_yaw,'LineWidth',2)
plot(f_ar,'LineWidth',2)
plot(f_vol,'LineWidth',2)

legend('Age','Association','Velocity','Yaw Rate','Aspect Ratio','Volume')

title('Existence Factors Over Time')
xlabel('Time Step')
ylabel('Factor Value')

grid on

%% Plot existence probability

subplot(2,1,2)

plot(existence,'LineWidth',2)
hold on
yline(0.5,'--')

title('Existence Probability Over Time')
xlabel('Time Step')
ylabel('Probability')

grid on