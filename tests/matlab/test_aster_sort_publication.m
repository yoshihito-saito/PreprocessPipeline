function test_aster_sort_publication(base)
% Use a fresh synthetic directory. A conflicting second target forces a
% rollback after the first result has already been published.
assert(~isfolder(base));
mkdir(base);
sessionFile = fullfile(base,'case.session.mat');
spikesFile = fullfile(base,'case.spikes.cellinfo.mat');
metricsFile = fullfile(base,'case.cell_metrics.cellinfo.mat');
session.general.name = 'case';
session.general.version = 1;
other = 123;
save(sessionFile,'session','other');
save(metricsFile,'other');
session.general.version = 2;
spikes = struct('UID',1);
cell_metrics = struct('UID',1);
failed = false;
try
    publish_aster_sort_results(sessionFile,session,spikes,cell_metrics);
catch err
    assert(contains(err.message,'FileAlreadyExistsException'),err.message);
    failed = true;
end
assert(failed && ~isfile(spikesFile));
assert(load(metricsFile).other == 123 && load(sessionFile).session.general.version == 1);
assert(numel(dir(fullfile(base,'*.mat'))) == 2);
movefile(metricsFile,fullfile(base,'untouched.mat'));
publish_aster_sort_results(sessionFile,session,spikes,cell_metrics);
saved = load(sessionFile);
assert(saved.session.general.version == 2 && saved.other == 123);
assert(load(spikesFile).spikes.UID == 1 && load(metricsFile).cell_metrics.UID == 1);
assert(load(fullfile(base,'untouched.mat')).other == 123);
assert(numel(dir(fullfile(base,'*.mat'))) == 4);
disp('ROLLBACK_AND_RETRY_OK');
end
