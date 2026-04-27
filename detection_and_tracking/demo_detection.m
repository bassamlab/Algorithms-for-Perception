close all; clear; clc;

%% Simulation parameters
num_frames = 40;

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

% rectangle dimensions (like vehicles)
lengths = [4.5 2.0 5.0];
widths  = [1.8 0.8 2.2];

orientations = [0 180 0] * pi/180;

dist_thresh = 0.5;

figure

for t=1:num_frames

    clf   % clear figure for animation

    P = [];

    for i=1:size(cluster_centers,1)

        %% move cluster
        cluster_centers(i,:) = cluster_centers(i,:) + velocity(i,:);

        cx = cluster_centers(i,1);
        cy = cluster_centers(i,2);

        L = lengths(i);
        W = widths(i);
        theta = orientations(i);

        %% generate rectangular point cloud

        n_points = 120;

        x_local = (rand(n_points,1)-0.5) * L;
        y_local = (rand(n_points,1)-0.5) * W;

        R = [cos(theta) -sin(theta); sin(theta) cos(theta)];

        pts = (R * [x_local y_local]')';

        pts(:,1) = pts(:,1) + cx;
        pts(:,2) = pts(:,2) + cy;

        pts = pts + randn(size(pts))*0.02;

        z = abs(randn(n_points,1))*0.3;

        P = [P; pts z];

    end

    %% clustering
    clusters = helper_euclidean_clustering(P(:,1:2),dist_thresh);

    %% raw point cloud
    subplot(3,1,1)
    scatter(P(:,1),P(:,2),5,'k','filled')
    title(['Point Cloud Frame ',num2str(t)])
    axis equal
    axis([-25 25 -8 5])
    grid on
    hold on

    plot([-25,25],[2.4,2.4],'black-')
    plot([-25,25],[-1.8,-1.8],'black-')
    plot([-25,25],[-6.0,-6.0],'black-')

    hold off


    %% clustered point cloud
    subplot(3,1,2)
    hold on

    colors = lines(length(clusters));

    for c=1:length(clusters)

        pts = clusters{c};
        scatter(pts(:,1),pts(:,2),10,'filled','MarkerFaceColor',colors(c,:))

    end

    plot([-25,25],[2.4,2.4],'black-')
    plot([-25,25],[-1.8,-1.8],'black-')
    plot([-25,25],[-6.0,-6.0],'black-')

    title('Detected Clusters')
    axis equal
    axis([-25 25 -8 5])
    grid on
    hold off


    %% bounding box detection
    subplot(3,1,3)
    hold on

    for c=1:length(clusters)

        pts = clusters{c};

        detection = helper_fit_detection(pts);

        scatter(pts(:,1),pts(:,2),5,'k')
        helper_draw_bbox(detection)

    end

    plot([-25,25],[2.4,2.4],'black-')
    plot([-25,25],[-1.8,-1.8],'black-')
    plot([-25,25],[-6.0,-6.0],'black-')

    title('Detected Objects')
    axis equal
    axis([-25 25 -8 5])
    grid on
    hold off


    drawnow   % force rendering for animation

end