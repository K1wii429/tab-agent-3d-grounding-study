import re
import json
import shutil
from transformers import Sam3Processor, Sam3Model
from functools import partial

import os
import sys
sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
from mm_utils.utils import *
from agent.prompts import REACT_SYSTEM_PROMPT, SKILL_SYSTEM_PROMPT
from agent.client import Client
from agent.memory import Memory
from agent.skills import SkillLibrary
from agent.tools.base import ToolContext
from agent.tools.registry import ToolRegistry

class AgentLoop:
    def __init__(self, 
                 client_id='Qwen/Qwen3-VL-32B-Instruct',
                 sam_path='facebook/sam3',

                 cache_dir='./tab_workspace',
                 skill_dir='./agent/skills',
                 scannet_video_path='scannet-frames',
                 scannet_info_path='scannet-dataset',

                 max_steps=20,
                 
            ):
        print(f"Loading Client: {client_id}...")
        self.client = Client(client_id)
        print("Loading SAM...")
        self.sam3_processor, self.sam3 = self.initialize_sam_model(sam_path)

        self.cache_dir = cache_dir
        self.scannet_video_path = scannet_video_path
        self.scannet_info_path = scannet_info_path

        self.skill_library = SkillLibrary(skill_dir)
        self.skill_library.load_skills()

        self.tool_context = ToolContext(
            client=self.client,
            sam_processor=self.sam3_processor,
            sam_model=self.sam3,
            cache_dir=self.cache_dir,
            scannet_video_path=self.scannet_video_path,
            scannet_info_path=self.scannet_info_path
        )
        self.tool_registry = ToolRegistry(self.tool_context)

        self.memory = Memory()

        self.max_steps = max_steps

    def to(self, device):
        if self.client.mode == 'local':
            self.client.model.to(device)
        # bnb int8 模型在加载时已上卡（hf_device_map），禁止再次 .to()
        if not getattr(self.sam3, 'hf_device_map', None):
            self.sam3.to(device)

    def initialize_sam_model(self, model_name):
        processor = Sam3Processor.from_pretrained(model_name)
        _dev = os.environ.get("TAB_SAM_DEVICE", "")
        _dtype = os.environ.get("TAB_SAM_DTYPE", "").lower()
        if _dev.startswith("cuda") and _dtype in ("fp16", "float16", "half"):
            # 单卡跑 SAM3（VLM 走 API）没有显存压力，但 fp16 更快更省
            import torch
            model = Sam3Model.from_pretrained(model_name, dtype=torch.float16)
            model.to(_dev)
            print(f"[SAM3] fp16 loaded on {_dev}")
        elif _dev.startswith("cuda") and os.environ.get("TAB_SAM_INT8", "0") == "1":
            # 显存共存：SAM3 int8 weight-only（torchao）上卡 ~1.9GB；计算仍 fp16
            # ⚠️ 已实测不可用（0 检出），默认关闭，仅保留代码备查
            import torch
            from torchao.quantization import quantize_, int8_weight_only
            model = Sam3Model.from_pretrained(model_name, dtype=torch.float16)
            quantize_(model, int8_weight_only())
            model.to(_dev)
        else:
            model = Sam3Model.from_pretrained(
                model_name,
            )
        return processor, model

    def _select_skill(self, query):
        print("🤖 Selecting the best skill for the task...")
        skill_registry = self.skill_library.get_skill_registry_text()        
        if not skill_registry:
            print("Warning: No skills found in library.")
            return None

        selection_prompt = SKILL_SYSTEM_PROMPT.format(
            skill_registry=skill_registry,
            query=query,
        )
        messages = [
            {"role": "user", "content": [{"type": "text", "text": selection_prompt},],}
        ]
        response = self.client.response(messages)
        selected_skill_name = response.strip().replace("'", "").replace('"', "")
        
        if self.skill_library.has_skill(selected_skill_name):
            print(f"✅ Selected Skill: [{selected_skill_name}]")
            return selected_skill_name
        else:
            print(f"⚠️ LLM hallucinated a skill: {selected_skill_name}. Fallback to none.")
            return None
        
    def _build_system_prompt(self, skill_content):
        tool_desc = self.tool_registry.get_tools_description()
        tool_names = ", ".join(self.tool_registry.get_tool_names())

        if not skill_content:
            skill_content = "No specific expert skill loaded. Please use your general knowledge and tools to solve the problem."

        system_prompt = REACT_SYSTEM_PROMPT.format(
            skill_description=skill_content,
            tool_descriptions=tool_desc,
            tool_names=tool_names,
        )
        return system_prompt

    def _parse_output(self, text: str):
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        # 容忍各种前缀/包裹变体：
        #   "Action: query_parse({...})"
        #   "Action: Tool Call: query_parse({...})"
        #   "Action: {query_parse}({...})"
        s = action_text.strip()
        s = re.sub(r"^(?:Action\s*:\s*)+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"^(?:Tool\s*Call|tool_call|Function\s*Call|Call)\s*:\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"^\{\s*([A-Za-z_]\w*)\s*\}\s*\(", r"\1(", s)

        m = re.match(r"^([A-Za-z_]\w*)\s*\((.*)\)\s*$", s, re.DOTALL)
        if not m:
            m = re.search(r"([A-Za-z_]\w*)\s*\((.*)\)", s, re.DOTALL)
        if not m:
            return None, None

        tool_name = m.group(1).strip()
        raw_args = m.group(2).strip()
        try:
            tool_args = json.loads(raw_args)
        except Exception:
            return None, None
        tool = self.tool_registry.get_tool(tool_name)
        return tool, tool_args
        
    def _make_cache_dir(self,):
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        os.mkdir(self.cache_dir)

    def run(self, query):

        task_success = False

        selected_skill_name = self._select_skill(query)
        skill_content = self.skill_library.get_skill_description(selected_skill_name)
        sys_prompt = self._build_system_prompt(skill_content)

        self.memory.clear()
        self.memory.add_system_message(sys_prompt)
        self.memory.add_user_message(query)
        
        for step in range(self.max_steps):
            print(f"\n--- Step {step + 1} ---")
            response = self.client.response(self.memory.get_chat_history())
            self.memory.add_assistant_message(response)

            thought, action = self._parse_output(response)
            print(f"\nThought: {thought}")
            print(f"\nAction: {action}")

            if not isinstance(action, str) or not action.strip():
                # 模型没按格式给 Action（action 为 None）时，提示重写并进入下一步，
                # 不要让整个查询抛 TypeError 直接崩掉
                print("\n⚠️ 未解析到 Action，要求模型重写格式")
                self.memory.add_user_message(
                    "Observation: Your last reply contained no parsable `Action:` line. "
                    "Please reply again with a brief `Thought:` followed by exactly one line "
                    "`Action: tool_name({...})`, or terminate with `Finish[...]` / `Abort[...]`."
                )
                continue

            # case A: SUCCESS (Finish)
            finish_match = re.match(r'^Finish\[(.*)\]$', action, re.DOTALL)
            if finish_match:
                final_answer = finish_match.group(1).strip()
                task_success = True
                print(f"\n✅ Task Finished Successfully. Final Answer: {final_answer}")
                break

            # case B: FAILURE (Abort)
            abort_match = re.match(r'^Abort\[(.*)\]$', action, re.DOTALL)
            if abort_match:
                failure_reason = abort_match.group(1).strip()
                task_success = False
                print(f"\n❌ Task Aborted by Agent. Reason: {failure_reason}")
                break
            
            tool = None
            tool_args = None
            observation = ""

            try:
                tool, tool_args = self._parse_action(f"Action: {action}")
            except Exception as e:
                observation = f"Error parsing action: {str(e)}"
            
            if tool:   
                print(f"\n** Executing Tool: {tool.name} **")
                try:
                    observation = tool.run(**tool_args)
                    print(f"** Tool execution success **")
                except Exception as e:
                    observation = f"Error executing tool {tool.name}: {str(e)}"
            else:
                if not observation:
                    observation = "Error: Invalid Action format. Please use strict format: ToolName(JSON_Args), Finish[result], or Abort[reason]."


            print(f"\nObservation: {observation}")
            self.memory.add_user_message(f"Observation: {observation}")

        save_json(self.memory.get_chat_history(), os.path.join(self.cache_dir, 'chat_history.json'))

        return task_success