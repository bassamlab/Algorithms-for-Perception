close all; clear; clc;

%% Simulation parameters
num_frames = 40;
dt = 0.1;

cluster_centers = [
0 0
10 2
20 -4
];

velocity = [
0.5 0.0
-0.5 0.0
-1.0 0.0
];

lengths = [4.5 2.0 5.0];
widths  = [1.8 0.8 2.2];

orientations = [0 180 0] * pi/180;

dist_thresh = 0.5;
min_detection_points = 20;
%% Kalman filter matrices

F = [
1 0 dt 0 0 0
0 1 0 dt 0 0
0 0 1 0 0 0
0 0 0 1 0 0
0 0 0 0 1 dt
0 0 0 0 0 1
];

H = [
1 0 0 0 0 0
0 1 0 0 0 0
0 0 0 0 1 0
];

R = diag([0.2^2 0.2^2 deg2rad(5)^2]);

%% Wiener process noise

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

Q = G*W*G';

%% Track storage
tracks = struct('x',{},'P',{},'L',{},'W',{});

figure

for t=1:num_frames

clf

P = [];

%% Generate point cloud
for i=1:size(cluster_centers,1)

cluster_centers(i,:) = cluster_centers(i,:) + velocity(i,:);

cx = cluster_centers(i,1);
cy = cluster_centers(i,2);

L = lengths(i);
Wrect = widths(i);
theta = orientations(i);

n_points = 120;

x_local = (rand(n_points,1)-0.5)*L;
y_local = (rand(n_points,1)-0.5)*Wrect;

Rmat = [cos(theta) -sin(theta); sin(theta) cos(theta)];

pts = (Rmat*[x_local y_local]')';

pts(:,1) = pts(:,1)+cx;
pts(:,2) = pts(:,2)+cy;

pts = pts + randn(size(pts))*0.02;

z = abs(randn(n_points,1))*0.3;

P = [P; pts z];

end

%% Clustering
clusters = helper_euclidean_clustering(P(:,1:2),dist_thresh);

%% Kalman prediction
for i = 1:numel(tracks)

tracks(i).x = F * tracks(i).x;
tracks(i).P = F * tracks(i).P * F' + Q;

end

%% Cluster merging using predicted track bounding boxes

merged_clusters = clusters;
min_points_for_assignment = 10;

for i = 1:numel(tracks)

    bbox = helper_state_to_bbox(tracks(i).x, tracks(i).L, tracks(i).W);

    matched = [];

    for c = 1:length(merged_clusters)

        pts = merged_clusters{c};

        inside = inpolygon(pts(:,1), pts(:,2), bbox(:,1), bbox(:,2));

        if sum(inside) > min_points_for_assignment
            matched = [matched c];
        end

    end

    if length(matched) > 1

        merged_pts = [];

        for k = matched
            merged_pts = [merged_pts ; merged_clusters{k}];
        end

        % remove old clusters
        merged_clusters(matched) = [];

        % add merged cluster
        merged_clusters{end+1} = merged_pts;

    end

end

clusters = merged_clusters;

%% Detection (with minimum point requirement and yaw prior)

detections = [];

for c = 1:length(clusters)

    pts = clusters{c};

    if size(pts,1) < min_detection_points
        continue
    end

    yaw_prior = NaN;

    % check if cluster belongs to predicted track
    for i = 1:numel(tracks)

        bbox = helper_state_to_bbox(tracks(i).x, tracks(i).L, tracks(i).W);

        inside = inpolygon(pts(:,1), pts(:,2), bbox(:,1), bbox(:,2));

        if sum(inside) > min_points_for_assignment
            yaw_prior = tracks(i).x(5);
            break
        end

    end

    detections = [detections helper_fit_detection(pts, yaw_prior)];

end

%% Track update
for i=1:numel(tracks)

if isempty(detections)
continue
end

dists = zeros(length(detections),1);

for j=1:length(detections)

dx = detections(j).x - tracks(i).x(1);
dy = detections(j).y - tracks(i).x(2);

dists(j) = sqrt(dx^2 + dy^2);

end

[dm,id] = min(dists);

if dm < 3

z = [
detections(id).x
detections(id).y
detections(id).yaw
];

x_pred = tracks(i).x;
P_pred = tracks(i).P;

y = z - H*x_pred;
y(3) = atan2(sin(y(3)),cos(y(3)));

S = H*P_pred*H' + R;
K = P_pred*H'/S;

tracks(i).x = x_pred + K*y;
tracks(i).P = (eye(6)-K*H)*P_pred;

tracks(i).x(5) = atan2(sin(tracks(i).x(5)),cos(tracks(i).x(5)));

detections(id) = [];

end

end

%% Track creation
for j=1:length(detections)

newTrack.x = [
detections(j).x
detections(j).y
0
0
detections(j).yaw
0
];

newTrack.P = eye(6);
newTrack.L = detections(j).length;
newTrack.W = detections(j).width;

tracks(end+1) = newTrack;

end

%% Plot raw points
subplot(4,1,1)
scatter(P(:,1),P(:,2),5,'k','filled')
axis equal
axis([-25 25 -8 5])
title(['Point Cloud Frame ',num2str(t)])
grid on
hold on
plot([-25,25],[2.4,2.4],'black-')
plot([-25,25],[-1.8,-1.8],'black-')
plot([-25,25],[-6.0,-6.0],'black-')

%% Plot clusters
subplot(4,1,2)
hold on

plot([-25,25],[2.4,2.4],'black-')
plot([-25,25],[-1.8,-1.8],'black-')
plot([-25,25],[-6.0,-6.0],'black-')

colors = lines(length(clusters));

for c=1:length(clusters)

pts = clusters{c};
scatter(pts(:,1),pts(:,2),10,'filled','MarkerFaceColor',colors(c,:))

end

axis equal
axis([-25 25 -8 5])
title('Detected Clusters')
grid on
hold off

%% Plot detections + tracks
subplot(4,1,3)
hold on

for c=1:length(clusters)

pts = clusters{c};
det = helper_fit_detection(pts);

scatter(pts(:,1),pts(:,2),5,'k')
helper_draw_bbox(det)

end

plot([-25,25],[2.4,2.4],'black-')
plot([-25,25],[-1.8,-1.8],'black-')
plot([-25,25],[-6.0,-6.0],'black-')

axis equal
axis([-25 25 -8 5])
title('Detected Objects')
grid on
hold off

%% Plot detections + tracks
subplot(4,1,4)
hold on

for i=1:numel(tracks)

bbox = helper_state_to_bbox(tracks(i).x,tracks(i).L,tracks(i).W);
plot(bbox(:,1),bbox(:,2),'r','LineWidth',2)

plot(tracks(i).x(1),tracks(i).x(2),'rx')

end

plot([-25,25],[2.4,2.4],'black-')
plot([-25,25],[-1.8,-1.8],'black-')
plot([-25,25],[-6.0,-6.0],'black-')

axis equal
axis([-25 25 -8 5])
title('Tracked Objects')
grid on
hold off

drawnow

end