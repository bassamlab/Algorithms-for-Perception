function detection = helper_fit_detection(points, yaw_prior)

if nargin < 2
    yaw_prior = NaN;
end

N = size(points,1);

xmin = min(points(:,1));
xmax = max(points(:,1));
ymin = min(points(:,2));
ymax = max(points(:,2));

dx = xmax - xmin;
dy = ymax - ymin;

diameter = 2*sqrt((dx*dy)/pi);
min_diameter = 1.0;

% initialize struct
detection.type = "box";
detection.x = 0;
detection.y = 0;
detection.yaw = 0;
detection.length = 0;
detection.width = 0;
detection.r = 0;

%% Pedestrian / cylinder case

if diameter < min_diameter

    cx = mean(points(:,1));
    cy = mean(points(:,2));

    r = mean(sqrt((points(:,1)-cx).^2 + (points(:,2)-cy).^2));

    detection.type = "cylinder";
    detection.x = cx;
    detection.y = cy;
    detection.r = r;
    detection.yaw = 0;
    detection.length = 2*r;
    detection.width = 2*r;

else

%% L-shape / rectangle fit

    % if we have a predicted orientation → restrict search
    if isnan(yaw_prior)
        yaw_candidates = linspace(-pi/2,pi/2,40);
    else
        yaw_candidates = linspace(yaw_prior - pi*0.3, yaw_prior + pi*0.3, 20);
    end

    best_area = inf;

    for yaw = yaw_candidates

        R = [cos(-yaw) -sin(-yaw); sin(-yaw) cos(-yaw)];
        proj = (R * points')';

        xmin = min(proj(:,1));
        xmax = max(proj(:,1));
        ymin = min(proj(:,2));
        ymax = max(proj(:,2));

        L = xmax - xmin;
        W = ymax - ymin;

        area = L*W;

        if area < best_area
            best_area = area;
            best_yaw = yaw;
            best_bounds = [xmin xmax ymin ymax];
        end

    end

    xmin = best_bounds(1);
    xmax = best_bounds(2);
    ymin = best_bounds(3);
    ymax = best_bounds(4);

    L = xmax-xmin;
    W = ymax-ymin;

    R = [cos(best_yaw) -sin(best_yaw); sin(best_yaw) cos(best_yaw)];

    center_local = [(xmin+xmax)/2 (ymin+ymax)/2];
    center_global = (R * center_local')';

    detection.type = "box";
    detection.x = center_global(1);
    detection.y = center_global(2);
    detection.length = L;
    detection.width = W;
    detection.yaw = best_yaw;

end

%% existence probability

N0 = 100;
k = 0.05;

detection.existence = 1/(1+exp(-k*(N-N0)));

end