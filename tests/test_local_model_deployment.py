"""Local deployment must ignore stale business bundles and preserve endpoint limits."""
from pathlib import Path
import os,tempfile,unittest,uuid,shutil
from wj_ai.agent.agent import Agent,AgentConfig

class LocalDeploymentTests(unittest.TestCase):
    def test_current_source_wins_over_stale_archive_and_limits_reach_generator(self):
        from contextlib import contextmanager
        @contextmanager
        def workspace():
            base=Path(os.environ.get('WJ_TEST_TMP',tempfile.gettempdir())).resolve()
            folder=base/('wj-deployment-test-'+uuid.uuid4().hex)
            folder.mkdir()
            try:yield folder
            finally:
                assert folder.resolve().is_relative_to(base)
                shutil.rmtree(folder)
        with workspace() as folder:
            root=Path(folder);(root/'models').mkdir()
            (root/'models/model-old.tar.gz').write_bytes(b'An obsolete archive must never be loaded in source mode')
            (root/'config.yml').write_text('pipeline:\n  - name: LLMCommandGenerator\n    llm: local\n',encoding='utf-8')
            (root/'endpoints.yml').write_text('models:\n  local:\n    type: openai\n    model: test-local-command\n    api_key: LOCAL\n    api_base: http://127.0.0.1:8765/v1\n    max_tokens: 128\n    timeout: 90\ntracker_store:\n  type: memory\nnlg:\n  rephrase:\n    enabled: false\n',encoding='utf-8')
            agent=Agent.load(root,config=AgentConfig(prefer_project_source=True))
            config=agent.command_generator.config
            self.assertEqual(config.model,'test-local-command')
            self.assertEqual(config.max_tokens,128)
            self.assertEqual(config.timeout,90)
            self.assertEqual(config.api_base,'http://127.0.0.1:8765/v1')
if __name__=='__main__':unittest.main()
