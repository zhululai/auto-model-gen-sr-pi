import os
import msm_lib as msm


# config_path = os.path.join("arena-serial", "config.json")
config_path = os.path.join("arena-parallel", "config.json")
# config_path = os.path.join("arena-cyclic", "config.json")
config = msm.load_config(config_path)
log = msm.load_log(config)
model = msm.generate_model(log, config)
msm.save_model(model, config)
model = msm.load_model(config)
msm.show_model(model)
