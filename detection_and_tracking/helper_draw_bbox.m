function helper_draw_bbox(det)

if det.type == "cylinder"

    ang = linspace(0,2*pi,50);
    x = det.x + det.r*cos(ang);
    y = det.y + det.r*sin(ang);

    plot(x,y,'r','LineWidth',2)

else

    L = det.length;
    W = det.width;

    corners = [
        L/2  W/2
        L/2 -W/2
       -L/2 -W/2
       -L/2  W/2
        L/2  W/2
    ];

    R = [cos(det.yaw) -sin(det.yaw); sin(det.yaw) cos(det.yaw)];

    corners = (R * corners')';

    corners(:,1) = corners(:,1) + det.x;
    corners(:,2) = corners(:,2) + det.y;

    plot(corners(:,1),corners(:,2),'r','LineWidth',2)

end

end