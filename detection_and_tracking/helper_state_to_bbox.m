function bbox = helper_state_to_bbox(x,L,W)

yaw = x(5);

corners = [
 L/2  W/2
 L/2 -W/2
-L/2 -W/2
-L/2  W/2
 L/2  W/2
];

R = [cos(yaw) -sin(yaw); sin(yaw) cos(yaw)];

corners = (R*corners')';

corners(:,1) = corners(:,1) + x(1);
corners(:,2) = corners(:,2) + x(2);

bbox = corners;

end