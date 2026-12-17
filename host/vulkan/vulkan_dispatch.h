// Copyright (C) 2018 The Android Open Source Project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include "goldfish_vk_dispatch.h"

namespace gfxstream {
namespace host {
namespace vk {

VulkanDispatch* vkDispatch(bool forTesting = false);
bool vkDispatchValid(const VulkanDispatch* vk);

// Fill in dispatch entries the loader left null because the promoted-to-core name and its original
// KHR name resolve differently on this driver at this API version. Call right after
// init_vulkan_dispatch_from_instance/device: a decoder that calls the core entry unchecked jumps
// to 0 instead, which a guest can trigger at will and which kills the whole process.
void fillMissingDispatchAliases(VulkanDispatch* vk);

// Copy global Vulkan commands from the global dispatch table into an instance dispatch table when
// init_vulkan_dispatch_from_instance left them null. Per the Vulkan specification, calling
// vkGetInstanceProcAddr(non_null_instance, "vkCreateInstance" / "vkEnumerateInstance*") returns
// null on strict loaders such as Android's /system/lib64/libvulkan.so.
void fillMissingInstanceGlobals(const VulkanDispatch* gvk, VulkanDispatch* ivk);

}  // namespace vk
}  // namespace host
}  // namespace gfxstream
