% Benchmark B, base MATLAB R2025b. Array axes are (x,y,t,condition).
assert(strcmp(version('-release'), '2025b'), 'This benchmark requires MATLAB R2025b.');
root = fileparts(fileparts(mfilename('fullpath')));
output = fullfile(root, 'data');
if ~exist(output, 'dir')
    mkdir(output);
end
suiteClock = tic;
alpha0 = 0.05;
alpha2 = 0.015;
nominal = [0.05, 1.2];
% Twelve points on the interpolation rectangle and four strictly interior
% holdouts. All combinations have unique parameter pairs.
[a, q] = ndgrid([0.02, 0.04, 0.06, 0.08], [0.8, 1.2, 1.6]);
parameters = [a(:), q(:); 0.03, 1.0; 0.05, 1.0; 0.05, 1.4; 0.07, 1.4];
train_indices = 1:12;
test_indices = 13:16;
x = linspace(0, 1, 129);
y = x;
t = linspace(0, 1, 201);
x_ref = linspace(0, 1, 257);
y_ref = x_ref;
t_ref = linspace(0, 1, 401);

% Warm up the same solver path before recording solve latencies.
solve_cn(17, 11, alpha0, nominal, alpha2);
[coarse, coarse_s, coarse_residual] = solve_cn(65, 101, alpha0, nominal, alpha2);
[u_nominal, medium_s, medium_residual] = solve_cn(129, 201, alpha0, nominal, alpha2);
[u_ref, fine_s, fine_residual] = solve_cn(257, 401, alpha0, nominal, alpha2);
fine_on_coarse = u_ref(1:4:end, 1:4:end, 1:4:end);
medium_on_coarse = u_nominal(1:2:end, 1:2:end, 1:2:end);
cf = difference_metrics(coarse, fine_on_coarse);
mf = difference_metrics(medium_on_coarse, fine_on_coarse);
cm = difference_metrics(coarse, medium_on_coarse);
mf_native = difference_metrics(u_nominal, u_ref(1:2:end, 1:2:end, 1:2:end));
order = log2(cm.rel_l2 / mf.rel_l2);
assert(cf.rel_l2 > mf.rel_l2 && order > 1.7 && order < 2.3, ...
    'Nominal solution failed the joint space/time grid-refinement check.');
fprintf('Grid verification: coarse/fine %.8g, medium/fine %.8g, order %.5f\n', ...
    cf.rel_l2, mf.rel_l2, order);

u_conditions = zeros(129, 129, 201, size(parameters,1), 'single');
condition_seconds = zeros(size(parameters,1),1);
condition_residuals = condition_seconds;
for i = 1:size(parameters,1)
    [u_conditions(:,:,:,i), condition_seconds(i), condition_residuals(i)] = ...
        solve_cn(129, 201, alpha0, parameters(i,:), alpha2);
    fprintf('Condition %02d (%.2f, %.2f): %.6f s\n', i, parameters(i,:), condition_seconds(i));
end
[xx, yy] = ndgrid(x_ref, y_ref);
alpha_ref = diffusivity(xx, yy, alpha0, nominal(1), alpha2);

timing = struct('matlab_release', version('-release'), 'matlab_version', version, ...
    'architecture', computer, 'method', 'CN with midpoint face coefficients; AMD sparse Cholesky', ...
    'precision', 'double precision solves, single precision saved temperature trajectories', ...
    'timing_scope', ['tic/toc includes grid, matrix, factorization, time stepping and trajectory storage; ' ...
    'excludes launch, verification and disk I/O; single warmup on 17 x 17 x 11'], ...
    'condition_parameters', parameters, 'train_indices_matlab', train_indices, ...
    'test_indices_matlab', test_indices, 'condition_solve_seconds', condition_seconds, ...
    'condition_last_step_relative_linear_residual', condition_residuals, ...
    'serial_16_query_seconds', sum(condition_seconds), 'nominal_parameters', nominal);
timing.grid_check = struct('grids', [65 65 101;129 129 201;257 257 401], ...
    'dt', [0.01 0.005 0.0025], 'solve_seconds', [coarse_s medium_s fine_s], ...
    'last_step_relative_linear_residual', [coarse_residual medium_residual fine_residual], ...
    'coarse_vs_fine_common65', cf, 'medium_vs_fine_common65', mf, ...
    'coarse_vs_medium_common65', cm, 'medium_vs_fine_common129', mf_native, ...
    'observed_order_joint_refinement', order);
assert(max([coarse_residual; medium_residual; fine_residual; condition_residuals]) < 1e-10);

matTemp = fullfile(output, 'benchmark_B_matlab.partial.mat');
save(matTemp, 'x', 'y', 't', 'x_ref', 'y_ref', 't_ref', 'u_conditions', ...
    'u_nominal', 'u_ref', 'alpha_ref', 'parameters', 'nominal', ...
    'train_indices', 'test_indices', 'alpha0', 'alpha2', '-v6');
movefile(matTemp, fullfile(output, 'benchmark_B_matlab.mat'), 'f');
timing.matlab_workload_seconds = toc(suiteClock);
jsonTemp = fullfile(output, 'matlab_timing_and_grid_check.partial.json');
fid = fopen(jsonTemp, 'wt', 'n', 'UTF-8');
assert(fid >= 0, 'Cannot open timing file.');
fprintf(fid, '%s\n', jsonencode(timing, PrettyPrint=true));
fclose(fid);
movefile(jsonTemp, fullfile(output, 'matlab_timing_and_grid_check.json'), 'f');
fprintf('MATLAB workload %.6f s\n', timing.matlab_workload_seconds);

function [field, seconds, lastResidual] = solve_cn(n, nt, a0, operating, a2)
clock = tic;
h = 1 / (n-1);
dt = 1 / (nt-1);
axisInterior = (1:n-2) * h;
[x, y] = ndgrid(axisInterior, axisInterior);
m = n-2;
count = m^2;
index = reshape(1:count, m, m);
east = diffusivity(x+h/2, y, a0, operating(1), a2) / h^2;
west = diffusivity(x-h/2, y, a0, operating(1), a2) / h^2;
north = diffusivity(x, y+h/2, a0, operating(1), a2) / h^2;
south = diffusivity(x, y-h/2, a0, operating(1), a2) / h^2;
ix = index(1:end-1,:);
jx = index(2:end,:);
iy = index(:,1:end-1);
jy = index(:,2:end);
ex = east(1:end-1,:);
ny = north(:,1:end-1);
diagonal = -(east + west + north + south);
% Shared face coefficients give equal and opposite fluxes for neighbors.
L = sparse([index(:); ix(:); jx(:); iy(:); jy(:)], ...
    [index(:); jx(:); ix(:); jy(:); iy(:)], ...
    [diagonal(:); ex(:); ex(:); ny(:); ny(:)], count, count);
J = speye(count) + (dt/2)*L;
K = speye(count) - (dt/2)*L;
permutation = symamd(K);
factor = chol(K(permutation,permutation), 'lower');
transposeFactor = factor';
u = 0.2 * sin(pi*x(:)) .* sin(pi*y(:));
spatialSource = operating(2) * exp(-30*((x(:)-0.5).^2+(y(:)-0.5).^2));
sourceTime = 1 - 0.3*cos(2*pi*(0:nt-1)*dt);
field = zeros(n,n,nt,'single');
field(2:end-1, 2:end-1, 1) = reshape(u,m,m);
for k = 2:nt
    rhs = J*u + (dt/2)*(sourceTime(k-1)+sourceTime(k))*spatialSource;
    u(permutation) = transposeFactor \ (factor \ rhs(permutation));
    field(2:end-1, 2:end-1, k) = reshape(u,m,m);
end
seconds = toc(clock);
% Verify the last linear solve outside the timed section.
lastResidual = norm(K*u - rhs) / norm(rhs);
assert(all(isfinite(field), 'all') && min(field, [], 'all') >= -1e-7);
end

function a = diffusivity(x, y, a0, a1, a2)
a = a0 + a1*exp(-((x-0.35).^2+(y-0.65).^2)/(2*0.16^2)) ...
    + a2*sin(pi*x).*sin(pi*y);
end

function metrics = difference_metrics(field, reference)
reference = double(reference(:));
delta = double(field(:)) - reference;
metrics = struct('rel_l2', norm(delta)/norm(reference), ...
    'mae', mean(abs(delta)), 'linf', max(abs(delta)));
end
